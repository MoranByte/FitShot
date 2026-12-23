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


def accumulate(ptr, indices, data, columns, size):
    scores = np.zeros(size)
    for col in columns:
        for j in range(ptr[col], ptr[col + 1]):
            scores[indices[j]] += data[j]
    return scores


try:
    from numba import njit
except ImportError:
    fast_scores = None
else:
    fast_scores = njit(accumulate, nogil=True)


class Retriever:
    """Index training code only, preserving case and repeated terms."""

    def __init__(self, training):
        self.pool = list(training)
        docs = [row["code"].split() for row in self.pool]
        if not any(docs):
            raise ValueError("Empty training corpus")
        from scipy.sparse import csr_matrix

        reference = BM25Okapi(docs, k1=1.5, b=0.75, epsilon=0.25)
        vocab = {term: i for i, term in enumerate(reference.idf)}
        indices = []
        counts = []
        indptr = [0]
        for document in reference.doc_freqs:
            for term, frequency in document.items():
                indices.append(vocab[term])
                counts.append(frequency)
            indptr.append(len(indices))
        tf = np.array(counts, dtype=np.int64)
        lengths = np.array(reference.doc_len)
        norm = reference.k1 * (
            1 - reference.b + reference.b * lengths / reference.avgdl
        )
        values = np.array(list(reference.idf.values()))[indices] * (
            tf * (reference.k1 + 1) / (tf + np.repeat(norm, np.diff(indptr)))
        )
        self.matrix = csr_matrix(
            (values, indices, indptr), shape=(len(self.pool), len(vocab))
        ).tocsc()
        self.vocabulary = vocab

    def get_scores(self, text):
        # CSC matvec visits columns in query order, including repeated terms.
        columns = [self.vocabulary[t] for t in text.split() if t in self.vocabulary]
        if fast_scores is not None:
            m = self.matrix
            return fast_scores(
                m.indptr,
                m.indices,
                m.data,
                np.array(columns, dtype=np.int64),
                m.shape[0],
            )
        return self.matrix[:, columns] @ np.ones(len(columns))

    def rank(self, query):
        scores = self.get_scores(query)
        indices, values, _, _ = select_top_bottom_indices(scores, 80)
        return dict(rank=indices[:30], scores=values[:6])

    def retrieve(self, query, n=5):
        if not 1 <= n <= min(30, len(self.pool)):
            raise ValueError("Invalid n")
        return [self.pool[i] for i in self.rank(query)["rank"][:n]]
