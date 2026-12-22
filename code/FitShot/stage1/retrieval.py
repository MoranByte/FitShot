import numpy as np
from rank_bm25 import BM25Okapi


def select_top_bottom_indices(scores, k):
    scores = np.asarray(scores)
    k = min(k, len(scores))
    if k <= 0:
        return [], [], [], []
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
    bottom_indices = np.argpartition(scores, k - 1)[:k]
    bottom_indices = bottom_indices[np.argsort(scores[bottom_indices])]
    top_result = top_indices.tolist()
    bottom_result = bottom_indices.tolist()
    top_scores = [float(scores[idx]) for idx in top_result]
    bottom_scores = [float(scores[idx]) for idx in bottom_result]
    return top_result, top_scores, bottom_result, bottom_scores


class Retriever:
    """Index training code only, preserving case and repeated terms."""

    def __init__(self, training):
        self.pool = list(training)
        docs = [row["code"].split() for row in self.pool]
        if not any(docs):
            raise ValueError("Empty training corpus")
        self.index = BM25Okapi(docs, k1=1.5, b=0.75, epsilon=0.25)

    def retrieve(self, query, n=5):
        if not 1 <= n <= len(self.pool):
            raise ValueError("Insufficient pool or invalid n")
        scores = self.index.get_scores(query.split())
        indices, _, _, _ = select_top_bottom_indices(scores, max(80, n))
        return [self.pool[i] for i in indices[:n]]
