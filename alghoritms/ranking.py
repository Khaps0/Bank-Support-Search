import numpy as np

def rrf_fuse(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank)
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return [doc for doc, scor in ranked]

def minmax(scores):
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    return {doc: (score - low) / (high - low) if high > low else 0.0 for doc, score in scores.items()}


def convex_fuse(dense_scores, bm25_scores, alpha=0.5, normalize=True):
    if not 0 <= alpha <= 1:
        raise ValueError("alpha должен быть от 0 до 1")
    dense = dict(dense_scores)
    sparse = dict(bm25_scores)
    if normalize:
        dense, sparse = minmax(dense), minmax(sparse)
    
    combined = {doc: alpha * dense.get(doc, 0.0) + (1 - alpha) * sparse.get(doc, 0.0) for doc in dense.keys() | sparse.keys()}
    return sorted(combined, key=lambda doc: (-combined[doc], doc))


def rerank(query, candidates, docs, judge, k=10):
    if not candidates:
        return []
    pairs = [(query, docs[d]) for d in candidates]
    scores = np.asarray(judge.predict(pairs, batch_size=32)).reshape(-1)
    order = np.argsort(-scores, kind="stable")
    return [candidates[i] for i in order[:k]]
