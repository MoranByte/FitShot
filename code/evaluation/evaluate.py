"""Compare selected candidates with fixed counts and an oracle."""
import argparse
import json
import numpy as np
from fitshot import select


def evaluate(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique IDs in a nonempty dataset")
    if len({r["protocol"] for r in rows}) != 1 or not rows[0]["protocol"]:
        raise ValueError("Use a single scoring protocol")
    code = [r["code_nll"] for r in rows]
    chosen = select(code, [r["prefix_nll"] for r in rows])
    scores = np.array([r["quality"] for r in rows], dtype=float)
    if scores.shape != np.shape(code) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite quality score per candidate")
    fixed = scores.mean(axis=0)
    return dict(
        fixed=fixed.tolist(),
        best_fixed_n=int(fixed.argmax() + 1),
        fitshot=float(scores[np.arange(len(rows)), chosen - 1].mean()),
        oracle=float(scores.max(axis=1).mean()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=argparse.FileType("r", encoding="utf-8"))
    print(
        json.dumps(evaluate([json.loads(line) for line in parser.parse_args().input]))
    )
