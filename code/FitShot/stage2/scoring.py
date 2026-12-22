"""Causal scoring masks for the Repair prompt protocol."""


def body_positions(tokenizer, ids, n=8):
    text = tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    end = text.find("</Repair>")
    end = len(text) if end < 0 else end
    for start in range(max(0, end - 9), end):
        if text[start] == "<" and "</Repair>".startswith(text[start:end]):
            end = start
            break
    start = len(text[:end]) - len(text[:end].lstrip())
    opening = text[:end].find("<Repair>")
    if opening >= 0:
        start = opening + len("<Repair>")
    boundaries = [0] + [
        len(
            tokenizer.decode(
                ids[:i], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        )
        for i in range(1, len(ids) + 1)
    ]
    return [
        i
        for i, t in enumerate(ids)
        if t not in tokenizer.all_special_ids
        and boundaries[i + 1] > start
        and boundaries[i] < end
        and text[max(start, boundaries[i]) : min(end, boundaries[i + 1])].strip()
    ][:n]


def query_mask(tokenizer, prompt, code, task):
    marker = "###Code:\n" if task == "comment" else "###Diff:\n"
    start = prompt.rfind(marker) + len(marker)
    if start < len(marker):
        raise ValueError("Missing query marker")
    if prompt[start : start + len(code)] != code:
        raise ValueError("Query mismatch")
    enc = tokenizer(
        prompt, add_special_tokens=task == "comment", return_offsets_mapping=True
    )
    ps = [
        i
        for i, (a, b) in enumerate(enc["offset_mapping"])
        if i > 0
        and a < start + len(code)
        and b > start
        and enc["input_ids"][i] not in tokenizer.all_special_ids
    ]
    if not ps:
        raise ValueError("Empty query span")
    return enc["input_ids"], ps


def score(model, tokenizer, prompt, code, task, generated_ids):
    """Replay cached IDs on a single-device causal LM with a standard linear head."""
    import torch
    import torch.nn.functional as F

    if model.training:
        raise ValueError("Call model.eval() before scoring")
    ids, positions = query_mask(tokenizer, prompt, code, task)
    body = body_positions(tokenizer, generated_ids)
    targets = positions + [len(ids) + i for i in body]
    end = body[-1] + 1 if body else 0
    head = model.get_output_embeddings()
    backbone = model.model if hasattr(model, "model") else model.transformer
    with torch.inference_mode():
        x = torch.tensor([ids + list(generated_ids[:end])], device=head.weight.device)
        hidden = backbone(input_ids=x, use_cache=False).last_hidden_state
        weight = head.weight.float()
        bias = None if head.bias is None else head.bias.float()
        losses = []
        for indices in torch.tensor(targets, device=x.device).split(32):
            logits = F.linear(hidden[0, indices - 1].float(), weight, bias)
            cap = getattr(model.config, "final_logit_softcapping", None)
            if cap:
                logits = (logits / cap).tanh() * cap
            logits = logits + getattr(model, "final_logits_bias", 0)
            losses.extend(
                F.cross_entropy(logits, x[0, indices], reduction="none").tolist()
            )
    c, p = losses[: len(positions)], losses[len(positions) :]
    return dict(
        code_nll=sum(c) / len(c),
        prefix_nll=sum(p) / len(p) if p else None,
        prefix_token_nll=p,
        body_positions=body,
        query_positions=positions,
        backend="torch-fp32-head-v1",
        torch_version=str(torch.__version__),
    )
