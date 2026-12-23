def adaptive(scores, real_sixth=True):
    if len(scores) < 5 + int(real_sixth):
        raise ValueError("Insufficient BM25 scores")
    v = list(scores[:5]) + [scores[5] if real_sixth else 0.0]
    return max(range(1, 6), key=lambda i: v[i - 1] - v[i])
