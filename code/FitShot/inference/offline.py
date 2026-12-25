"""Generate complete candidates and preserve each backend's selection scores."""
from .generation import prepare, digest
from .logprobs import sampled
from .protocol import name, policy, comment_probe
from ..selection.prefix_nll import body_positions


def create(args, limit):
    from .rope import install_rope_capacity

    install_rope_capacity(limit, args.output.with_suffix(".rope.jsonl"))
    from vllm import LLM

    return LLM(
        model=str(args.model),
        trust_remote_code=args.trust_model_code,
        dtype="bfloat16",
        max_model_len=limit,
        enforce_eager=True,
        gpu_memory_utilization=args.memory_fraction,
        max_num_seqs=5,
        num_gpu_blocks_override=args.kv_blocks,
        max_num_batched_tokens=limit,
        seed=20261019,
        disable_log_stats=True,
    )


def generate(engine, tok, task, q, pool, order, limits, ranking):
    from vllm import SamplingParams

    context, cap = limits
    strategy = policy(task, name(tok), ranking)
    trials = []
    for n in range(1, 6):
        ids, pos, rank = prepare(tok, task, q, pool, order[:n])
        reserve = min(cap, context - len(ids))
        t = dict(
            n=n,
            demo_indices=rank,
            prompt_tokens=len(ids),
            prompt_sha256=digest(ids),
            generated_token_ids=[],
            generated_token_logprobs=[],
            prediction="",
            raw="",
            segments=[],
            finish_reason="context_overflow",
            max_tokens=max(0, reserve),
            query_positions=pos,
        )
        trials.append(t)
        if reserve <= 0:
            continue
        if strategy == "vllm-commit":
            from ..prompts import render, messages

            prompt = render(tok, messages(task, q["code"], [pool[i] for i in rank]))
            start = prompt.rindex("###Diff:\n" + q["code"]) + len("###Diff:\n")
            offsets = tok(
                prompt, add_special_tokens=False, return_offsets_mapping=True
            )["offset_mapping"]
            pos = [
                j
                for j, (a, b) in enumerate(offsets)
                if a >= start and b <= start + len(q["code"]) and b > a
            ]
            if not pos:
                raise ValueError("No whole diff tokens")
            t["query_positions"] = pos
        generated = t["generated_token_ids"]
        screen = strategy == "vllm-screen"
        while len(generated) < reserve:
            start = len(generated)
            count = min(8, reserve - start) if screen else reserve - start
            need = not start and strategy.startswith("vllm")
            params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                top_k=-1,
                n=1,
                max_tokens=count,
                stop=["</Repair>"],
                logprobs=1,
                prompt_logprobs=1 if need else None,
            )
            result = engine.generate(
                prompt_token_ids=[ids + generated],
                sampling_params=params,
                use_tqdm=False,
            )[0]
            if list(result.prompt_token_ids) != ids + generated:
                raise ValueError("Prompt changed during generation")
            o = result.outputs[0]
            if need:
                tables = result.prompt_logprobs or []
                t["query_logprobs"] = [
                    float(tables[j][ids[j]].logprob)
                    if j < len(tables) and tables[j] and ids[j] in tables[j]
                    else None
                    for j in pos
                ]
            generated.extend(o.token_ids)
            t["generated_token_logprobs"].extend(sampled(o))
            t["segments"].append(
                dict(
                    start=start,
                    end=len(generated),
                    max_tokens=count,
                    prompt_logprobs=1 if need else None,
                    reason=o.finish_reason,
                    raw=o.text,
                    stop_reason=getattr(o, "stop_reason", None),
                )
            )
            raw = tok.decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            t.update(
                raw=raw,
                finish_reason=o.finish_reason,
                stop_reason=getattr(o, "stop_reason", None),
                prediction=raw.split("</Repair>", 1)[0]
                .split("<Repair>", 1)[-1]
                .strip(),
            )
            if not o.token_ids or o.finish_reason != "length" or "</Repair>" in raw:
                break
            if screen and len(body_positions(tok, generated)) >= 8:
                t["prefix_end"] = len(generated)
                screen = False
    return dict(
        idx=q["idx"], sample_id=q["id"], trials=trials, selector_protocol=strategy
    )


def replay(engine, tok, task, q, pool, row, limits):
    """HF FP32 body replay for the full-output-NLL baseline, separate selector."""
    strategy = row["selector_protocol"]
    for t in row["trials"]:
        ids, pos, _ = prepare(tok, task, q, pool, t["demo_indices"])
        if digest(ids) != t["prompt_sha256"]:
            raise ValueError("Prompt changed")
        t.update(
            code_nll=None,
            prefix_nll=None,
            full_nll=None,
            prefix_losses=[],
            body_token_nll=[],
            replay_code_nll=None,
        )
        if t["finish_reason"] == "context_overflow":
            continue
        body = t["body_positions"]
        generated = t["generated_token_ids"]
        targets = pos + [len(ids) + i for i in body]
        losses = engine.losses(ids + generated, targets) if targets else []
        p = losses[-len(body) :] if body else []
        t.update(body_token_nll=p, full_nll=sum(p) / len(p) if p else None)
        t["replay_code_nll"] = sum(losses[: len(pos)]) / len(pos)
        if strategy == "hf-fp32-head":
            t["code_nll"] = t["replay_code_nll"]
            prefix = p[:8]
        elif strategy == "hf-comment":
            probe = comment_probe(engine, tok, q, pool, t["demo_indices"], limits)
            t["probe"] = probe
            t["code_nll"] = probe["code_nll"]
            prefix = [probe["prefix_losses"][i] for i in probe["prefix_positions"]]
        else:
            c = t["query_logprobs"]
            if None in c:
                raise ValueError("Missing prompt probability")
            t["code_nll"] = -sum(c) / len(c)
            prefix = [-t["generated_token_logprobs"][i] for i in t["prefix_positions"]]
        t.update(
            prefix_losses=prefix,
            prefix_nll=sum(prefix) / len(prefix) if prefix else None,
        )
    return row
