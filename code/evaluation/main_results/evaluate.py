"""Per-method metrics on a common ordered test split."""
import argparse, json
from pathlib import Path
import numpy as np
from ...run_fitshot import rows
from ...selection.fitshot import select
from ...baselines.random_selection import random_n
from ...baselines.adaptive_k import adaptive
from ...baselines.mbr import mbr
from ...baselines.full_output_nll import choose
from ...baselines.fixed_k import best_fixed
from ...baselines.oracle import oracle
from ..metrics import compute
from ..ablation.components import components
from ..sensitivity.sweep import sweep, extended
from ..ablation.bootstrap import bootstrap


def evaluate(path, jar=None, roberta=None, family=None, long_prefix=False):
    keys, replay_code, body = [], [], []
    protocol = None
    refs, answers, code, prefix, losses, mbr_n, full_n, gaps, six, ids = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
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
            if family or long_prefix:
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
        losses.append([t["prefix_losses"] for t in trials])
        keys.append(r.get("code_identity"))
        if long_prefix:
            replay_code.append([t.get("replay_code_nll") for t in trials])
            for t in trials:
                values = t["body_token_nll"]
                if (
                    len(values) != len(t["body_positions"])
                    or not np.isfinite(np.asarray(values, float)).all()
                ):
                    raise ValueError("Incomplete HF body losses")
            body.append([t["body_token_nll"] for t in trials])
        mbr_n.append(mbr(text))
        full_n.append(choose(trials))
        if r["ranking"] == "bm25":
            gaps.append(adaptive(r["scores"], False))
            six.append(adaptive(r["scores"]))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or repeated samples")
    if len(ids) != protocol[0].get("count", len(ids)):
        raise ValueError("Incomplete evaluation split")
    info = dict(samples=len(ids), protocol=protocol)
    if protocol[1]["stage"] == "online":
        return dict(
            info,
            FitShot={
                k: float(v.mean())
                for k, v in compute(answers, refs, task, jar, roberta).items()
            },
        )
    code, prefix = np.asarray(code, float), np.asarray(prefix, float)
    methods = {f"fixed_{n}": np.full(len(ids), n) for n in range(1, 6)}
    methods.update(
        FitShot=select(code, prefix),
        Random=random_n(len(ids)),
        MBR=mbr_n,
        Full_output_NLL=full_n,
    )
    if gaps:
        methods.update(Adaptive_k=gaps, Adaptive_k_6th=six)
    # Only now use references for reporting, post-hoc Best-Fixed and Oracle.
    cols = [
        compute(list(pred), refs, task, jar, roberta)
        for pred in zip(*answers, strict=True)
    ]
    scores = {k: np.stack([c[k] for c in cols], axis=1) for k in cols[0]}
    fixed = best_fixed(scores["BLEU"])
    methods.update(Best_Fixed=np.full(len(ids), fixed), Oracle=oracle(scores["BLEU"]))

    full8 = np.array([all(len(v) == 8 for v in row) for row in losses])

    def summary(choices):
        n = np.asarray(choices)
        chosen = {k: v[np.arange(len(ids)), n - 1] for k, v in scores.items()}
        return dict(
            counts=np.bincount(n, minlength=6)[1:].tolist(),
            metrics={k: float(v.mean()) for k, v in chosen.items()},
            full8_metrics={k: float(v[full8].mean()) for k, v in chosen.items()}
            if full8.any()
            else None,
        )

    result = dict(
        info,
        full8_rows=int(full8.sum()),
        best_fixed_n=fixed,
        methods={k: summary(v) for k, v in methods.items()},
    )
    # Exact expectation under uniform choice, independent of the seeded draw.
    result["random_expected"] = {
        "metrics": {k: float(v.mean()) for k, v in scores.items()},
        "full8_metrics": {k: float(v[full8].mean()) for k, v in scores.items()}
        if full8.any()
        else None,
    }
    if np.isfinite(code).all():
        variants = components(code, prefix)
        result["ablation"] = {k: summary(v) for k, v in variants.items()}
        if family:
            result["bootstrap"] = bootstrap(
                keys, scores, methods["FitShot"], variants, family
            )
    elif family:
        raise ValueError("Bootstrap requires complete code losses")
    else:
        result[
            "ablation_error"
        ] = "Missing code loss. Archived ablation requires all five."
    result["sensitivity"] = {k: summary(v) for k, v in sweep(code, losses)}
    if long_prefix:
        result["hf_sensitivity"] = {
            k: summary(v) for k, v in extended(replay_code, body)
        }
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("input", type=Path)
    a.add_argument("--meteor-jar", type=Path)
    a.add_argument("--roberta", type=Path)
    a.add_argument(
        "--bootstrap", type=int, choices=(30, 60), help="BLEU comparison family size"
    )
    a.add_argument(
        "--extended",
        action="store_true",
        help="Run HF sensitivity through the full answer",
    )
    args = a.parse_args()
    print(
        json.dumps(
            evaluate(
                args.input, args.meteor_jar, args.roberta, args.bootstrap, args.extended
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
