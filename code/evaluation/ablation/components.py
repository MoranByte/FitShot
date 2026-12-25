"""Single-signal selectors from Section 7.2."""
import numpy as np


def components(code, prefix):
    if not np.isfinite(code).all():
        raise ValueError("Ablation requires all five input scores")
    output = np.where(np.isfinite(prefix), prefix, np.inf).argmin(1) + 1
    # The prefix-only baseline uses two demonstrations for an empty row.
    output[~np.isfinite(prefix).any(1)] = 2
    return dict(code_only=code.argmin(1) + 1, prefix_only=output)
