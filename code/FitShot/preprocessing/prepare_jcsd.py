"""Convert tokenized JCSD JSONL in original row order."""
import json


def rows(root, split):
    with (root / f"{split}.jsonl").open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            yield dict(
                idx=i,
                id=f"jcsd:{split}:{i}",
                code=" ".join(" ".join(r["code_tokens"]).replace("\n", " ").split()),
                nl=" ".join(" ".join(r["docstring_tokens"]).replace("\n", "").split()),
            )


def separate(text, lengths):
    parts = []
    start = 0
    for size in lengths:
        parts.append(text[start : start + size])
        start += size
    if start != len(text):
        raise ValueError("Source token boundary mismatch")
    return " ".join(parts)


def official(root, split, config):
    """Apply recorded token boundaries and quotation styles to TL-CodeSum."""
    import gzip

    texts = (root / f"jcsd_{split}.jsonl").read_text(encoding="utf-8").splitlines()
    code = (root / f"jcsd_{split}.token.code").read_text(encoding="utf-8").splitlines()
    with gzip.open(config / f"jcsd_{split}.lengths.gz", "rt") as f:
        for idx, line in enumerate(f):
            i, c, n, quotes = json.loads(line)
            ref = json.loads(texts[i])
            number, source = code[i].split("\t", 1)
            if int(number) != ref["id"]:
                raise ValueError("Code/comment ID mismatch")
            chars = [
                ch
                for ch in ref["comment"].lower()
                if not ch.isspace() and ord(ch) not in (34, 39, 96)
            ]
            for j, ch in quotes:
                chars.insert(j, chr(ch))
            yield dict(
                idx=idx,
                id=f"jcsd:{split}:{idx}",
                code=separate("".join(source.split()), c),
                nl=separate("".join(chars), n),
            )
