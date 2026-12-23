"""FitShot selection for aligned candidate matrices."""

import numpy as np


def select(code_nll, prefix_nll, alpha=0.6):
    """Return one-based demonstration counts for rows with columns n=1,...,K.

    Use None or NaN for unavailable losses. If no prefix is usable,
    fall back to the lowest available code NLL.
    """
    code, prefix = (np.asarray(a, dtype=float) for a in (code_nll, prefix_nll))
    if code.ndim != 2 or code.shape != prefix.shape or not code.shape[1]:
        raise ValueError("Expected matching samples x candidates matrices")
    if not 0 <= alpha <= 1 or any(
        np.any(a < 0) or np.isinf(a).any() for a in (code, prefix)
    ):
        raise ValueError(
            "Expected nonnegative finite losses or null, and alpha in [0, 1]"
        )
    available = np.isfinite(code)
    if not available.any(axis=1).all():
        raise ValueError("No usable code NLL for at least one sample")
    valid = available & np.isfinite(prefix)
    scores = np.where(valid, alpha * code + (1 - alpha) * prefix, np.inf)
    minimum = np.where(valid.any(axis=1), scores.min(axis=1), 0.0)
    tied = scores - minimum[:, None] <= 1e-12
    fallback = np.where(available, code, np.inf).argmin(axis=1)
    return 1 + np.where(valid.any(axis=1), tied.argmax(axis=1), fallback)
