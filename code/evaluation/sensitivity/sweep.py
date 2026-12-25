"""One-factor sensitivity analysis for Figure 5."""
import numpy as np
from ...selection.fitshot import select


def sweep(code, losses):
    code = np.asarray(code, float)
    if not np.isfinite(code).all():
        raise ValueError("Replay the generation cache to obtain all HF input scores")
    for n in (1, 2, 4, 6, 8, 10, 12, 16, 24, 32, None):
        prefix = np.asarray(
            [[sum(v[:n]) / len(v[:n]) if v else np.nan for v in row] for row in losses]
        )
        for step in (range(1, 10) if n == 8 else (6,)):
            alpha = step / 10
            yield f"N{n or 'Full'}_alpha{alpha:.1f}", select(code, prefix, alpha)
