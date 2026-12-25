def adaptive(scores):
    """Choose the count before the largest consecutive BM25 score gap."""
    if len(scores) < 6:
        raise ValueError("Six BM25 scores are required for five gaps")
    return max(range(1, 6), key=lambda i: scores[i - 1] - scores[i])
