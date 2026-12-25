"""Fixed-count range and per-input coverage in Figures 2 and 3."""
import numpy as np


def count_profile(bleu, fixed):
    best = bleu == bleu.max(axis=1, keepdims=True)
    at = best[:, fixed - 1]
    fewer = best[:, : fixed - 1].any(axis=1)
    more = best[:, fixed:].any(axis=1)
    groups = dict(
        best_at_fixed=at,
        fewer=~at & fewer & ~more,
        more=~at & more & ~fewer,
        either_side=~at & fewer & more,
    )
    return dict(
        bleu_range=float(np.ptp(bleu.mean(axis=0))),
        coverage_pct=(100 * best.mean(axis=0)).tolist(),
        groups_pct={k: float(100 * v.mean()) for k, v in groups.items()},
    )
