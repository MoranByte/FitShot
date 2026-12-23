import sys, json
import numpy as np
from ...run_fitshot import rows
from pathlib import Path


def summary(path):
    data = {}
    for r in rows(path):
        if r.get("phase") == "warmup":
            continue
        values = data.setdefault(r["method"], {})
        if r["idx"] in values:
            raise ValueError("Duplicate sample")
        values[r["idx"]] = [
            r[k]
            for k in ["latency_ms", "decoded_tokens", "prefill_tokens_actual", "bleu"]
        ]
    if not data or len({tuple(sorted(v)) for v in data.values()}) != 1:
        raise ValueError("Unpaired data")
    for method, values in data.items():
        a = np.asarray(list(values.values()))
        yield dict(
            method=method,
            count=len(a),
            mean_ms=a[:, 0].mean(),
            median_ms=np.median(a[:, 0]),
            p95_ms=np.percentile(a[:, 0], 95),
            decoded=a[:, 1].mean(),
            prefill=a[:, 2].mean(),
            BLEU=a[:, 3].mean() * 100,
        )


if __name__ == "__main__":
    print(json.dumps(list(summary(Path(sys.argv[1]))), indent=2))
