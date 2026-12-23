"""Single query at a time, method order rotated for every query."""
import random, time
import torch
from ..metrics.bleu import sentence_bleu
from ...inference.logprobs import finalize

METHODS = ["Random", "Adaptive-k", "FitShot", "MBR", "ConE"]


def benchmark(trial, queries, pool, ranks, size, warmup):
    test = random.Random(42).sample(range(len(queries)), size)
    warm = random.Random(42).sample(
        sorted(set(range(len(queries))) - set(test)), warmup
    )
    rng = random.Random(42)
    draws = {i: rng.randint(1, 5) for i in test + warm}

    def sync():
        if trial.e.device.type == "cuda":
            torch.cuda.synchronize()

    for phase, indices in [("warmup", warm), ("test", test)]:
        for j, i in enumerate(indices):
            q = queries[i]
            item = dict(ranks[i], random_n=draws[i])
            results = {}
            for method in METHODS[j % 5 :] + METHODS[: j % 5]:
                sync()
                start = time.perf_counter()
                row = trial.run(method, q, pool, item)
                sync()
                row.update(latency_ms=(time.perf_counter() - start) * 1000, phase=phase)
                row["bleu"] = sentence_bleu(row["prediction"], q["nl"])
                results[method] = finalize(row, trial.tok)
                yield row
            if phase == "warmup":
                ft = results["FitShot"]
                if ft["selected_n"] is None:raise ValueError("No scoreable candidate in warmup")
                n = ft["selected_n"] - 1
                if (
                    ft["trials"][n]["generated_token_ids"]
                    != results["MBR"]["trials"][n]["generated_token_ids"]
                ):
                    raise ValueError(
                        "Continuation differs from uninterrupted generation"
                    )
