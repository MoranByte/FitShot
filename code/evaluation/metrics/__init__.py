import numpy as np
from .bleu import sentence_bleu
from .exact_match import exact_match
from .meteor import normalized, meteor
from .cider import cider


def compute(pred, ref, task, jar=None):
    if not pred or len(pred) != len(ref):
        raise ValueError("Expected paired predictions and references")
    p, g = ([normalized(s, task) for s in texts] for texts in [pred, ref])
    results = dict(
        EM=list(map(exact_match, pred, ref)),
        BLEU=list(map(sentence_bleu, pred, ref)),
        CIDEr=cider(pred, ref),
    )
    if jar:
        results["METEOR"] = meteor(p, g, jar)
    return {k: np.asarray(v) * (1 if k == "CIDEr" else 100) for k, v in results.items()}
