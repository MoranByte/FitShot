"""Recompute each prefix from its own valid body losses."""
import numpy as np
from ...selection.fitshot import select
from ..ablation.components import single, fusion


def sweep(code, losses):
    for n in range(1, 9):
        prefix = np.asarray(
            [[sum(v[:n]) / len(v[:n]) if v else np.nan for v in row] for row in losses]
        )
        for step in range(11):
            alpha = step / 10
            yield f"N{n}_alpha{alpha:.1f}", select(code, prefix, alpha)
        if np.isfinite(code).all():
            yield f"prefix_N{n}", single(code, prefix, "prefix") + 1


def extended(code, losses):
    """Use complete HF replay losses for both terms, independent of selection."""
    code = np.asarray(code, float)
    if not np.isfinite(code).all():
        raise ValueError(
            "Extended sensitivity requires five HF code losses per query. Replay the generation cache."
        )
    for n in (1, 2, 4, 6, 8, 10, 12, 16, 24, 32, None):
        prefix = np.asarray(
            [[sum(v[:n]) / len(v[:n]) if v else np.nan for v in row] for row in losses]
        )
        label = n or "Full"
        yield f"fusion_{label}", fusion(code, prefix, 0.6, "commit", "raw") + 1
        yield f"prefix_{label}", single(code, prefix, "prefix") + 1
        if n == 8:
            for kind in ("raw", "zscore", "minmax"):
                for step in range(1, 10):
                    alpha = step / 10
                    yield f"{kind}_{alpha:.1f}", fusion(
                        code, prefix, alpha, "commit", kind
                    ) + 1
