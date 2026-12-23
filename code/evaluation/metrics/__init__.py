import numpy as np
from .bleu import sentence_bleu
from .exact_match import exact_match
from .meteor import normalized, meteor
from .rouge import rouge_l
from .cider import cider
from .bertscore import f1


def compute(pred, ref, task, jar=None, roberta=None):
    if not pred or len(pred) != len(ref):
        raise ValueError("Expected paired predictions and references")
    p, g = ([normalized(s, task) for s in texts] for texts in [pred, ref])
    results = dict(
        EM=list(map(exact_match, pred, ref)),
        BLEU=list(map(sentence_bleu, pred, ref)),
        ROUGE_L=list(map(rouge_l, p, g)),
        CIDEr=cider(pred, ref),
    )
    if jar:
        results["METEOR"] = meteor(p, g, jar)
    if roberta:
        results["BERTScore_F1"] = f1(pred, ref, roberta)
    return {k: np.asarray(v) * (1 if k == "CIDEr" else 100) for k, v in results.items()}
