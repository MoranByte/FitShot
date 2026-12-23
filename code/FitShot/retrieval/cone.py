import math


def cone_order(scores, original_ranks=None):
    if original_ranks is None:
        original_ranks = list(range(len(scores)))
    if len(original_ranks) != len(scores):
        raise ValueError("Mismatched candidate ranks")
    if len(scores) < 5:
        raise ValueError("ConE requires at least five candidates")
    return sorted(
        range(len(scores)),
        key=lambda i: (
            scores[i] if scores[i] is not None else math.inf,
            original_ranks[i],
        ),
    )[:5]


def rerank(engine, tok, task, q, pool, item, context):
    from ..inference.generation import prepare

    scores = []
    for j in item["rank"]:
        ids, pos, _ = prepare(tok, task, q, pool, [j])
        scores.append(sum(engine.losses(ids, pos)) if len(ids) < context else None)
    return dict(
        rank=[item["rank"][j] for j in cone_order(scores)],
        source_indices=item["rank"],
        cone_nll=scores,
        scores=item["scores"],
    )
