import numpy as np
from time import perf_counter
from .retrieval import dense_search, ivf_search, ivf_memory_bytes
from scipy import stats

def ndcg_at_k(ranking, rels, k=10):
    dcg = 0
    idcg = 0
    for i, doc in enumerate(ranking[:k], 1):
        dcg += (2 ** rels.get(doc, 0) - 1) / np.log2(i + 1)

    sorted_rels = sorted(rels.values(), reverse=True)[:k]
    for i, rel in enumerate(sorted_rels, 1):
        idcg += (2 ** rel - 1) / np.log2(i + 1)
    return dcg / idcg if idcg != 0 else 0.0


def average_precision(ranking, rels):
    rel_cnt = 0
    for x in rels.values():
        if x >= 1:
            rel_cnt += 1

    total = 0
    rel_num = 0
    for rank, doc in enumerate(ranking, 1):
        if rels.get(doc, 0) >= 1:
            rel_num += 1
            total += rel_num / rank

    return total / rel_cnt if rel_cnt else 0.0


def reciprocal_rank(ranking, rels):
    for rank, doc in enumerate(ranking, 1):
        if rels.get(doc, 0) >= 1:
            return 1 / rank
    return 0.0


def evaluate_rankings(rankings, qrels, k=10):
    per_query = {}
    for qid in sorted(qrels):
        ranking = rankings[qid]
        rels = qrels[qid]
        per_query[qid] = {
            f"nDCG@{k}": ndcg_at_k(ranking, rels, k),
            "AP": average_precision(ranking, rels),
            "RR": reciprocal_rank(ranking, rels),
        }

    overall = {
        f"nDCG@{k}": float(np.mean([m[f"nDCG@{k}"] for m in per_query.values()])),
        "MAP": float(np.mean([m["AP"] for m in per_query.values()])),
        "MRR": float(np.mean([m["RR"] for m in per_query.values()])),
    }
    return overall, per_query


def paired_significance(final, baseline):
    final = np.asarray(final, dtype=float)
    baseline = np.asarray(baseline, dtype=float)

    d = final - baseline
    n = len(d)
    mean = d.mean()
    se = d.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)

    if np.all(d == 0):
        p_t = p_w = 1.0
    else:
        if np.all(d == d[0]):
            p_t = 0.0
        else:
            l, p_t = stats.ttest_rel(final, baseline)
        l, p_w = stats.wilcoxon(final, baseline)

    return {
        "mean_difference": float(mean),
        "ci95": (float(mean - tcrit * se), float(mean + tcrit * se)),
        "p_ttest": float(p_t),
        "p_wilcoxon": float(p_w),
        "wins": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "losses": int((d < 0).sum()),
    }

def recall_at_k(ann, exact, k=10):
    exact = exact[:k]
    return len(set(ann[:k]) & set(exact)) / len(exact) if exact else 0.0


def compare_ivf(vectors, doc_ids, query_vectors, ivf, nprobes=None, k=10):
    nlist = len(ivf["centroids"])
    if nprobes is None:
        nprobes = sorted({n for n in (1, 2, 4, 8, 16, nlist) if n <= nlist})

    dense_search(query_vectors[0], vectors, doc_ids, k=k)
    exact = []
    exact_times = []
    for q in query_vectors:
        start = perf_counter()
        exact.append(dense_search(q, vectors, doc_ids, k=k))
        exact_times.append((perf_counter() - start) * 1000)
    rows = [{
        "method": "Exact",
        f"recall@{k}": 1.0,
        "mean_candidates": len(vectors),
        "scanned": 1.0,
        "memory_bytes": vectors.nbytes,
        "mean_ms": float(np.mean(exact_times)),
        "median_ms": float(np.median(exact_times)),
    }]

    for nprobe in nprobes:
        recalls = []
        counts = []
        times = []
        ivf_search(query_vectors[0], vectors, doc_ids, ivf, nprobe=nprobe, k=k)
        for i, query_vector in enumerate(query_vectors):
            start = perf_counter()
            found, count = ivf_search(query_vector, vectors, doc_ids, ivf, nprobe=nprobe, k=k)
            times.append((perf_counter() - start) * 1000)
            recalls.append(recall_at_k(found, exact[i], k))
            counts.append(count)
        rows.append({
            "method": f"IVF nprobe={nprobe}",
            f"recall@{k}": float(np.mean(recalls)),
            "mean_candidates": float(np.mean(counts)),
            "scanned": float(np.mean(counts) / len(vectors)),
            "memory_bytes": ivf_memory_bytes(vectors, ivf),
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
        })
    return rows
