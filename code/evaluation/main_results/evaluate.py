"""Per-method metrics on a common ordered test split."""
import argparse, json
from pathlib import Path
import numpy as np
from ...run_fitshot import rows
from ...selection.fitshot import select
from ...baselines.random_selection import random_n
from ...baselines.adaptive_k import adaptive
from ...baselines.mbr import mbr
from .counts import count_profile
from ...baselines.fixed_k import best_fixed
from ...baselines.oracle import oracle
from ..metrics import compute
from ..ablation.components import components
from ..sensitivity.sweep import sweep


def evaluate(path, jar=None, sensitivity=False):
    replay_code, body = [], []
    protocol = None
    refs, answers, code, prefix = [], [], [], []
    mbr_n, gaps, ids = [], [], []
    for i, r in enumerate(rows(path)):
        key = [
            r["dataset"],
            r["run"],
            r["ranking"],
            r.get("score_run"),
            r["score_backend"],
        ]
        if i != r["idx"] or (protocol and key != protocol):
            raise ValueError("Mixed protocols or nonsequential data")
        protocol = key
        task = r["dataset"]["task"]
        ids.append(r["sample_id"])
        refs.append(r["reference"])
        if r["run"]["stage"] == "online":
            if sensitivity:
                raise ValueError("Analysis requires offline scored candidates")
            answers.append(r["prediction"])
            continue
        if not r.get("score_run") or r.get("full_score_backend") != "hf-fp32-head":
            raise ValueError("Run replay before evaluation")
        trials = r["trials"]
        if [t["n"] for t in trials] != list(range(1, 6)):
            raise ValueError("Expected five candidates")
        text = [t["prediction"] for t in trials]
        answers.append(text)
        code.append([t["code_nll"] for t in trials])
        prefix.append([t["prefix_nll"] for t in trials])
        if sensitivity:
            replay_code.append([t.get("replay_code_nll") for t in trials])
            for t in trials:
                values = t["body_token_nll"]
                if (
                    len(values) != len(t["body_positions"])
                    or not np.isfinite(np.asarray(values, float)).all()
                ):
                    raise ValueError("Incomplete HF body losses")
            body.append([t["body_token_nll"] for t in trials])
        if r["ranking"] == "bm25":
            mbr_n.append(mbr(text))
            gaps.append(adaptive(r["scores"]))
        elif r["ranking"] != "cone":
            raise ValueError("Expected BM25 or BM25 + ConE")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or repeated samples")
    if len(ids) != protocol[0].get("count", len(ids)):
        raise ValueError("Incomplete evaluation split")
    info = dict(samples=len(ids), protocol=protocol)
    if protocol[1]["stage"] == "online":
        return dict(
            info,
            FitShot={
                k: float(v.mean()) for k, v in compute(answers, refs, task, jar).items()
            },
        )
    code, prefix = np.asarray(code, float), np.asarray(prefix, float)
    methods = {"FitShot": select(code, prefix)}
    if gaps:
        methods.update({f"fixed_{n}": np.full(len(ids), n) for n in range(1, 6)})
        methods.update(Random=random_n(len(ids)), MBR=mbr_n, Adaptive_k=gaps)
    else:
        methods["ConE"] = np.full(len(ids), 5)
    # Only now use references for reporting, post-hoc Best-Fixed and Oracle.
    cols = [compute(list(pred), refs, task, jar) for pred in zip(*answers, strict=True)]
    scores = {k: np.stack([c[k] for c in cols], axis=1) for k in cols[0]}
    fixed = best_fixed(scores["BLEU"])
    methods["Best_Fixed"] = np.full(len(ids), fixed)
    if gaps:
        methods["Oracle"] = oracle(scores["BLEU"])

    def summary(choices):
        n = np.asarray(choices)
        return dict(
            counts=np.bincount(n, minlength=6)[1:].tolist(),
            metrics={
                k: float(v[np.arange(len(ids)), n - 1].mean())
                for k, v in scores.items()
            },
        )

    result = dict(
        info, best_fixed_n=fixed, methods={k: summary(v) for k, v in methods.items()}
    )
    if gaps:
        result["count_profile"] = count_profile(scores["BLEU"], fixed)
        if np.isfinite(code).all():
            result["ablation"] = {
                k: summary(v) for k, v in components(code, prefix).items()
            }
        else:
            result["ablation_error"] = "Missing input scores"
    if sensitivity:
        if not gaps:
            raise ValueError("Figure 5 uses BM25 rankings")
        result["sensitivity"] = {
            k: summary(v)["metrics"]["BLEU"] for k, v in sweep(replay_code, body)
        }
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("input", type=Path)
    a.add_argument("--meteor-jar", type=Path)
    a.add_argument(
        "--sensitivity",
        action="store_true",
        help="Evaluate Figure 5 settings with HF replay scores",
    )
    args = a.parse_args()
    print(
        json.dumps(
            evaluate(args.input, args.meteor_jar, args.sensitivity),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
