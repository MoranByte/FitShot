"""Recompute each prefix from its own valid body losses."""
import numpy as np
from ...selection.fitshot import select


def sweep(code, losses):
    for n in (1, 2, 4, 6, 8):
        prefix = np.asarray(
            [[sum(v[:n]) / len(v[:n]) if v else np.nan for v in row] for row in losses]
        )
        for step in range(11):
            alpha = step / 10
            yield f"N{n}_alpha{alpha:.1f}", select(code, prefix, alpha)
