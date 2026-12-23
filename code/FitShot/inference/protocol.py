"""The four additional models use their native template without automatic BOS."""
from pathlib import Path

NATIVE = (
    "deepseek-coder-6.7b-instruct",
    "starcoder2-15b-instruct-v0.1",
    "Yi-Coder-9B-Chat",
    "OpenCoder-8B-Instruct",
)
ORIGINAL = (
    "CodeLlama-7b-Instruct-hf",
    "CodeLlama-13b-Instruct-hf",
    "DeepSeek-Coder-V2-Lite-Instruct",
    "Llama-3.1-8B-Instruct",
    "codegemma-7b-it",
    "Qwen2.5-Coder-7B-Instruct",
)


def name(tok):
    return Path(getattr(tok, "name_or_path", "")).name


def policy(task, model, ranking):
    if ranking == "bm25":
        if model in NATIVE:
            return "vllm-screen"
        if model in ORIGINAL:
            return "hf-comment" if task == "comment" else "vllm-commit"
    return "hf-fp32-head"


def comment_probe(engine, tok, q, pool, rank, limits):
    """Original comment probe uses the model's own head and no extra BOS."""
    import torch
    from .generation import Trial, prepare
    from .logprobs import finalize

    trial = Trial(engine, tok, "comment", name(tok), limits)
    tok.fitshot_no_bos = True
    try:
        plan = prepare(tok, "comment", q, pool, rank)
    finally:
        tok.fitshot_no_bos = False
    ids, positions, _ = plan
    state = trial.start(plan, (0, None), False)
    if state["finish_reason"] is None:
        x = torch.tensor([ids], device=engine.device)
        h = engine.backbone(input_ids=x, use_cache=False).last_hidden_state
        total = 0.0
        for j in torch.tensor(positions, device=x.device).split(64):
            z = engine.model.lm_head(h[0, j - 1]).float()
            total += torch.nn.functional.cross_entropy(
                z, x[0, j], reduction="sum"
            ).item()
        state["code_nll"] = total / len(positions)
        trial.decode(state, partial=True, native=True)
    state.pop("kv", None)
    state.pop("last", None)
    state.update(
        backend="hf-native-head",
        sampling=dict(
            do_sample=False,
            max_new_tokens=limits[1],
            eos=list(trial.eos),
            stop=["</Repair>"],
        ),
    )
    finalize(dict(trials=[state]), tok)
    return state
