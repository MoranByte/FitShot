import math


def choose(trials):
    for key in ("full_nll", "code_nll"):
        valid = [
            (t[key], t["n"])
            for t in trials
            if t.get(key) is not None and math.isfinite(t[key])
        ]
        if valid:
            return min(valid)[1]
    raise ValueError("No valid loss for this query")
