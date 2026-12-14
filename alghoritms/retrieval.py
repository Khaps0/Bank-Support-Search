import re
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans

SEED = 20260605

def tokenize(text):
    return re.sub(r'[^a-z0-9]+', ' ', text.lower()).split()


def build_index(docs, tokenizer=tokenize):
    index = {}
    doc_len = {}
    for doc_id, text in docs.items():
        tokens = tokenizer(text)
        doc_len[doc_id] = len(tokens)
        for token, tf in Counter(tokens).items():
            if token not in index:
                index[token] = {}
            index[token][doc_id] = tf

    avgdl = sum(doc_len.values()) / len(doc_len) if doc_len else 0
    return {"index": index, "doc_len": doc_len, "avgdl": avgdl}


def bm25_search(data, query, k=100, k1=1.5, b=0.75, tokenizer=tokenize, with_scores=False):
    index = data["index"]
    doc_len = data["doc_len"]
    avgdl = data["avgdl"]
    scores = {}
    if avgdl == 0:
        return []

    for token in tokenizer(query):
        if token in index:
            postings = index[token]
            df = len(postings)
            idf = np.log((len(doc_len) - df + 0.5) / (df + 0.5) + 1)
            for doc_id, tf in postings.items():
                B = (k1 + 1) * tf / (tf + k1 * ((1 - b) + b * doc_len[doc_id] / avgdl))
                scores[doc_id] = scores.get(doc_id, 0) + B * idf

    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]
    return ranked if with_scores else [doc_id for doc_id, _ in ranked]


def get_embedings(model, texts, batch_size=64):
    vectors = model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def document_embedings(model, docs, batch_size=64):
    doc_ids = sorted(docs)
    vectors = get_embedings(model, [docs[d] for d in doc_ids], batch_size)
    return doc_ids, vectors


def dense_search(query_vector, vectors, doc_ids, k=100, with_scores=False):
    scores = vectors @ query_vector

    ids = np.asarray([doc_ids[i] for i in np.arange(len(vectors))], dtype=str)
    order = np.lexsort((ids, -scores))[:k]
    if with_scores:
        return [(doc_ids[i], float(scores[i])) for i in order]
    return [doc_ids[i] for i in order]


def build_ivf(vectors, n_clusters=None, seed=SEED):
    if n_clusters is None:
        n_clusters = max(1, round(np.sqrt(len(vectors))))

    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=15)
    labels = kmeans.fit_predict(vectors)
    centroids = kmeans.cluster_centers_
    ivf_lists = [np.flatnonzero(labels == group) for group in range(n_clusters)]
    return {"centroids": centroids, "ivf_lists": ivf_lists}


def ivf_search(query_vector, vectors, doc_ids, ivf, nprobe=8, k=100, with_scores=False):
    centroids = ivf["centroids"]
    ivf_lists = ivf["ivf_lists"]

    distances = np.sum((centroids - query_vector) ** 2, axis=1)
    groups = np.argsort(distances, kind="stable")[:nprobe]
    candidates = np.concatenate([ivf_lists[group] for group in groups])

    scores = vectors[candidates] @ query_vector
    ids = np.asarray([doc_ids[i] for i in candidates], dtype=str)
    order = np.lexsort((ids, -scores))[:k]
    if with_scores:
        return [(doc_ids[candidates[i]], float(scores[i])) for i in order], len(candidates)
    return [doc_ids[candidates[i]] for i in order], len(candidates)


def ivf_memory_bytes(vectors, ivf):
    return (vectors.nbytes + ivf["centroids"].nbytes + sum(rows.nbytes for rows in ivf["ivf_lists"]))