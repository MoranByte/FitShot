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
