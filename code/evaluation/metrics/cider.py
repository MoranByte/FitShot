import collections, math
from .bleu import tokens


def grams(s, n):
    words = s.split()
    return collections.Counter(
        tuple(words[i : i + n]) for i in range(len(words) - n + 1)
    )


def manual_cider(pred, ref, df, total):
    """Independent scalar implementation, without invoking project CIDEr scorer."""
    score = 0.0
    for n in range(1, 5):
        pc, rc = grams(pred, n), grams(ref, n)
        pv = {g: count * math.log(total / max(1, df[g])) for g, count in pc.items()}
        rv = {g: count * math.log(total / max(1, df[g])) for g, count in rc.items()}
        normp = math.sqrt(sum(v * v for v in pv.values()))
        normr = math.sqrt(sum(v * v for v in rv.values()))
        if normp and normr:
            score += sum(min(v, rv.get(g, 0)) * rv.get(g, 0) for g, v in pv.items()) / (
                normp * normr
            )
    # Reproduce the published COCO implementation's bigram-count length.
    lengthp, lengthr = sum(grams(pred, 2).values()), sum(grams(ref, 2).values())
    return score / 4 * 10 * math.exp(-((lengthp - lengthr) ** 2) / (2 * 6**2))


def cider(predictions, references):
    refs = [" ".join(tokens(r)) for r in references]
    df = collections.Counter()
    for r in refs:
        for n in range(1, 5):
            df.update(grams(r, n).keys())
    return [
        manual_cider(" ".join(tokens(p)), r, df, len(refs))
        for p, r in zip(predictions, refs, strict=True)
    ]
