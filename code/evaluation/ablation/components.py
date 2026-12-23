import numpy as np


def single(code, prefix, which):
    if which == "code":
        return code.argmin(1)
    result = np.where(np.isfinite(prefix), prefix, np.inf).argmin(1)
    result[~np.isfinite(prefix).any(1)] = 1
    return result


def fusion(code, prefix, alpha, task, kind=None):
    valid = np.isfinite(prefix)
    empty = ~valid.any(1)
    valid = valid.copy()
    valid[empty] = True
    prefix = np.where(np.isfinite(prefix), prefix, 0.0)
    kind = kind or ("zscore" if task == "comment" else "minmax")

    def norm(values):
        masked = np.where(valid, values, np.nan)
        if kind == "raw":
            return values
        if kind == "zscore":
            center = np.nanmean(masked, axis=1, keepdims=True)
            spread = np.nanstd(masked, axis=1, keepdims=True)
            denominator = np.where(spread > 0, spread, 1.0)
        else:
            center = np.nanmin(masked, axis=1, keepdims=True)
            spread = np.nanmax(masked, axis=1, keepdims=True) - center
            denominator = np.where(spread >= 1e-12, spread, 1.0)
        return (values - center) / denominator

    scores = np.where(valid, alpha * norm(code) + (1 - alpha) * norm(prefix), np.inf)
    if task == "comment":
        result = scores.argmin(1)
    else:
        result = (abs(scores - scores.min(1, keepdims=True)) <= 1e-12).argmax(1)
    result[empty] = code[empty].argmin(1)
    return result


def components(code, prefix):
    """Archived ablation uses the same 1e-12 tie rule on both tasks."""
    return dict(
        code_only=single(code, prefix, "code") + 1,
        prefix_only=single(code, prefix, "prefix") + 1,
        equal_raw50=fusion(code, prefix, 0.5, "commit", "raw") + 1,
        add_zscore60=fusion(code, prefix, 0.6, "commit", "zscore") + 1,
        add_minmax60=fusion(code, prefix, 0.6, "commit", "minmax") + 1,
    )
