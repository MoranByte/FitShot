from ..evaluation.metrics.bleu import sentence_bleu


def utilities(texts):
    return [
        sum(sentence_bleu(p, r) for j, r in enumerate(texts) if i != j)
        / (len(texts) - 1)
        for i, p in enumerate(texts)
    ]


def mbr(texts):
    scores = utilities(texts)
    return 1 + max(
        (i for i, p in enumerate(texts) if p.strip()), key=scores.__getitem__, default=0
    )
