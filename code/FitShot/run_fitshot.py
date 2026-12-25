"""Produce one JSONL artifact per stage. Never overwrite existing runs."""
import argparse, hashlib, json
from pathlib import Path
from importlib.metadata import version
import yaml
from .retrieval.bm25 import Retriever
from .retrieval.cone import rerank


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(b)
    return h.hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def aligned(path, qs, identity):
    for q, r in zip(qs, rows(path), strict=True):
        if (
            r["idx"] != q["idx"]
            or r["sample_id"] != q["id"]
            or r["dataset"] != identity
        ):
            raise ValueError("Dataset or ordering mismatch")
        yield r


def arguments():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "stage",
        choices=["retrieve", "cone", "generate", "replay", "online", "benchmark"],
    )
    a.add_argument("task", choices=["comment", "commit"])
    a.add_argument("data", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--input", type=Path)
    a.add_argument("--model", type=Path)
    a.add_argument("--tokenizer-backend", type=Path)
    a.add_argument("--trust-model-code", action="store_true")
    a.add_argument("--config", type=Path, default=Path("configs"))
    a.add_argument("--split", default="test", choices=["test", "valid"])
    a.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a.add_argument("--memory-fraction", default=0.5, type=float)
    a.add_argument(
        "--kv-blocks",
        type=int,
        help="Override vLLM KV cache size in blocks of 16 tokens",
    )
    a.add_argument("--limit", type=int)
    a.add_argument("--samples", type=int, default=500)
    a.add_argument("--warmup", type=int, default=10)
    args = a.parse_args()
    if args.stage != "retrieve" and not (args.input and args.model):
        a.error("Expected --input and --model")
    if args.limit is not None and args.limit < 1:
        a.error("Expected positive limit")
    if args.stage == "generate" and args.device != "cuda":
        a.error("vLLM generation requires CUDA")
    if args.output.exists():
        a.error("Output already exists")
    return args


def pipeline(a):
    stage, task = a.stage, a.task
    train = a.data / "train.jsonl"
    query = a.data / (a.split + ".jsonl")
    identity = dict(task=task, train=sha(train), queries=sha(query),split=a.split)
    pool = list(rows(train))
    qs = list(rows(query))[: a.limit]
    identity["count"]=len(qs)
    if len(pool) < 6 or not qs:
        raise ValueError("Require >=6 training examples and nonempty queries")
    if stage == "retrieve":
        index = Retriever(pool)
        for q in qs:
            yield dict(
                idx=q["idx"],
                sample_id=q["id"],
                dataset=identity,
                ranking="bm25",
                **index.rank(q["code"])
            )
        return

    import torch
    from .inference import model, offline
    from .inference.generation import Trial
    from .inference.logprobs import finalize
    from .evaluation.efficiency.benchmark import benchmark

    torch.manual_seed(42)
    cfg = yaml.safe_load((a.config / (task + ".yaml")).read_text())
    name = a.model.name
    context = cfg["codellama_context" if name.startswith("CodeLlama") else "context"]
    from .inference.protocol import NATIVE

    if name in NATIVE:
        context = min(
            16384,
            json.loads((a.model / "config.json").read_text()).get(
                "max_position_embeddings", 16384
            ),
        )
    limits = (context, cfg["max_new_tokens"])
    tok = model.tokenizer(a.model, a.tokenizer_backend, a.trust_model_code, task)
    files = sorted(
        f
        for f in a.model.iterdir()
        if f.suffix in {".json", ".safetensors", ".py", ".model"}
    )
    if not any(f.suffix == ".safetensors" for f in files):
        files += sorted(a.model.glob("*.bin"))
    revision = hashlib.sha256(
        json.dumps([(f.name, sha(f)) for f in files]).encode()
    ).hexdigest()
    binding = dict(
        model=name,
        revision=revision,
        tokenizer=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
        if tok.is_fast
        else revision,
    )
    source = hashlib.sha256(
        "".join(sha(f) for f in sorted(Path(__file__).parent.rglob("*.py"))).encode()
    ).hexdigest()
    run = dict(
        **binding,
        stage=stage,
        source=source,
        version=version("fitshot"),
        torch=str(torch.__version__),
        transformers=version("transformers"),
        device=a.device,
        context=context,
        input_sha256=sha(a.input)
    )
    records = aligned(a.input, qs, identity)
    engine = (
        offline.create(a, context)
        if stage == "generate"
        else model.load(a.model, a.device, a.trust_model_code)
    )
    trial = None if stage == "generate" else Trial(engine, tok, task, name, limits)
    if stage == "generate":
        run.update(
            vllm=version("vllm"),
            memory_fraction=a.memory_fraction,
            kv_blocks=a.kv_blocks,
        )
    sampling = dict(
        do_sample=False,
        max_new_tokens=limits[1],
        stop=["</Repair>"],
        seed=20261019 if stage == "generate" else 42,
    )
    if stage == "generate":
        sampling.update(temperature=0, top_p=1, top_k=-1, logprobs=1)
    else:
        sampling.update(eos=list(trial.eos))

    def generation_info(row, ranking):
        return dict(
            row,
            run=run,
            sampling=sampling,
            dataset=identity,
            ranking=ranking,
            generation_backend="vllm-bf16"
            if stage == "generate"
            else "hf-" + str(engine.model.lm_head.weight.dtype),
            logprob_base="natural",
            score_backend=None if stage == "generate" else "hf-fp32-head",
        )

    if stage == "benchmark":
        ranks = list(records)
        if any(r["ranking"] != "bm25" for r in ranks):
            raise ValueError("Benchmark requires BM25 ranks")
        for result in benchmark(trial, qs, pool, ranks, a.samples, a.warmup):
            yield generation_info(result, "bm25")
        return
    for q, r in zip(qs, records, strict=True):
        ranking = r["ranking"]
        if ranking == "cone" and any(r["run"][k] != v for k, v in binding.items()):
            raise ValueError("ConE model mismatch")
        if stage == "cone":
            if ranking != "bm25":
                raise ValueError("Expected BM25 input")
            yield dict(
                idx=q["idx"],
                sample_id=q["id"],
                dataset=identity,
                ranking="cone",
                run=run,
                **rerank(engine, tok, task, q, pool, r, context)
            )
        elif stage == "replay":
            if r["run"]["stage"] != "generate" or any(
                r["run"][k] != v for k, v in binding.items()
            ):
                raise ValueError("Wrong generation stage or model revision")
            if [t["n"] for t in r["trials"]] != list(range(1, 6)):
                raise ValueError("Incomplete candidates")
            for t in r["trials"]:
                if t["probability_status"] == "missing" or len(
                    t["generated_token_ids"]
                ) != len(t["generated_token_logprobs"]):
                    raise ValueError("Incomplete generation logprobs")
            result = offline.replay(engine, tok, task, q, pool, r, limits)
            result.update(
                score_run=run,
                code_identity=hashlib.sha256(" ".join(q["code"].split()).encode()).hexdigest(),
                score_backend=r["selector_protocol"],
                full_score_backend="hf-fp32-head",
                reference=q["nl"],
            )
            yield result
        elif stage == "generate":
            result = offline.generate(
                engine, tok, task, q, pool, r["rank"], limits, ranking
            )
            result["scores"] = r["scores"]
            yield generation_info(finalize(result, tok), ranking)
        else:
            result = trial.run("FitShot", q, pool, r)
            result["reference"] = q["nl"]
            yield generation_info(finalize(result, tok), ranking)


def main():
    a = arguments()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    from contextlib import nullcontext

    if a.stage == "retrieve":
        ctx = nullcontext()
    else:
        import torch

        ctx = torch.inference_mode()
    tmp = a.output.with_name(a.output.name+".partial")
    with ctx, tmp.open("x",encoding="utf-8") as out:
        for r in pipeline(a):
            print(
                json.dumps(r, ensure_ascii=False, allow_nan=False), file=out, flush=True
            )

    tmp.rename(a.output)

if __name__ == "__main__":
    main()
