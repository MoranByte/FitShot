"""Paired cluster bootstrap for FitShot minus each ablation."""
import numpy as np


def bootstrap(keys, scores, selected, variants, family):
    draws, batch = {60: (4000, 25), 30: (100000, 200)}[family]
    if not all(keys):
        raise ValueError("Missing query identities. Replay the generation cache.")
    _, groups = np.unique(keys, return_inverse=True)
    counts = np.bincount(groups)
    size = len(counts)
    if size < 2:
        raise ValueError("At least two distinct code clusters are required")
    rows = np.arange(len(keys))
    labels = [
        (name, metric)
        for name in variants
        for metric in ("BLEU", "METEOR", "ROUGE_L")
        if metric in scores
    ]
    delta = np.column_stack(
        [
            scores[m][rows, selected - 1] - scores[m][rows, variants[name] - 1]
            for name, m in labels
        ]
    )
    if not np.isfinite(delta).all():
        raise ValueError("Missing paired scores")
    sums = np.stack([np.bincount(groups, weights=x) for x in delta.T])
    rng = np.random.default_rng(20261024)
    samples = np.empty((draws, len(labels)))
    for start in range(0, draws, batch):
        idx = rng.integers(0, size, size=(batch, size))
        if family == 60:
            values = (sums[:, idx].sum(2) / counts[idx].sum(1)).T
        else:
            weights = np.stack([np.bincount(r, minlength=size) for r in idx]).astype(
                float
            )
            values = (weights @ sums.T) / (weights @ counts)[:, None]
        samples[start : start + batch] = values
    families = (30, 60) if family == 30 else (60,)
    levels = [0.025, 0.975]
    for n in families:
        levels.extend([0.025 / n, 1 - 0.025 / n])
    bounds = np.quantile(samples, levels, axis=0)
    comparisons = {}
    for j, (name, metric) in enumerate(labels):
        item = dict(gain=float(delta[:, j].mean()), ci95=bounds[:2, j].tolist())
        if metric == "BLEU":
            for i, n in enumerate(families, start=1):
                lo, hi = bounds[2 * i : 2 * i + 2, j].tolist()
                item[f"ci_bonferroni{n}"] = [lo, hi]
                item[f"significant{n}"] = lo > 0 or hi < 0
        comparisons.setdefault(name, {})[metric] = item
    return dict(clusters=size, draws=draws, seed=20261024, comparisons=comparisons)
