import argparse
import csv
import hashlib
import json
import pickle
import random
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

from alghoritms.retrieval import (
    SEED, build_index, bm25_search, get_embedings,
    document_embedings, build_ivf, dense_search, ivf_search,
)
from alghoritms.ranking import rrf_fuse, convex_fuse, rerank
from alghoritms.evaluation import evaluate_rankings, paired_significance, compare_ivf
from alghoritms.plots import save_plots


DATA = Path(__file__).resolve().parent / "data"
RESULTS = DATA.parent / "results"

TOP_K = 10
CANDIDATES = 100
RERANK_DEPTH = 50
NPROBE = 8



def load_corpus():
    docs = {}
    with (DATA / "corpus.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = str(row.get("doc_id", row.get("id")))
            text = row.get("text", row.get("content"))
            docs[doc_id] = (str(row.get("title") or "") + "\n" + text).strip()
    return docs


def load_queries():
    with (DATA / "queries.json").open(encoding="utf-8") as file:
        queries = json.load(file)
    return queries


def load_qrels():
    qrels = {}
    with (DATA / "qrels.tsv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            rel = int(row["relevance"])
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = rel
    return qrels


def timed(fn, *args, **kwargs):
    start = perf_counter()
    result = fn(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def build(docs, model):
    bm25, bm25_ms = timed(build_index, docs)
    (doc_ids, vectors), embedding_ms = timed(document_embedings, model, docs)
    ivf, ivf_ms = timed(build_ivf, vectors)

    save_table("build_times.csv", [
        {"metod": "BM25 index", "seconds": bm25_ms / 1000},
        {"metod": "Document embeddings", "seconds": embedding_ms / 1000},
        {"metod": "IVF training", "seconds": ivf_ms / 1000},
        {"metod": "Total", "seconds": (bm25_ms + embedding_ms + ivf_ms) / 1000},
    ])

    index = {
        "bm25": bm25,
        "doc_ids": doc_ids,
        "vectors": vectors,
        "ivf": ivf,
    }
    with (DATA / "indexes.pkl").open("wb") as file:
        pickle.dump(index, file)
    print("Индексы сохранены")
    return index


def load_index(docs, model, rebuild=False):
    path = DATA / "indexes.pkl"
    if path.exists() and not rebuild:
        with path.open("rb") as file:
            index = pickle.load(file)
        return index

    return build(docs, model)

def to_dict(encoding=0, lexical=0, vector=0, fusion=0, reranking=0):
    return {"encoding": encoding, "bm25": lexical, "vector": vector, "fusion": fusion, "reranking": reranking}


def search(query, query_vector, docs, index, judge, only_result=False, query_ms=0):
    vectors = index["vectors"]
    doc_ids = index["doc_ids"]
    ivf = index["ivf"]

    bm25_scores, bm25_ms = timed(bm25_search, index["bm25"], query, k=CANDIDATES, with_scores=True)
    (ivf_scores, count), ivf_ms = timed(ivf_search, query_vector, vectors, doc_ids, ivf, nprobe=NPROBE, k=CANDIDATES, with_scores=True)
    bm25 = [doc for doc, score in bm25_scores]
    dense = [doc for doc, score in ivf_scores]

    bm25_ivf, rrf_ms = timed(rrf_fuse, [bm25, dense])
    final, final_ms = timed(rerank, query, bm25_ivf[:RERANK_DEPTH], docs, judge, k=TOP_K)

    if not only_result:
        return final

    exact, exact_ms = timed(dense_search, query_vector, vectors, doc_ids, k=CANDIDATES)
    hybrid, hybrid_ms = timed(rrf_fuse, [bm25, exact])
    convex, convex_ms = timed(convex_fuse, ivf_scores, bm25_scores, alpha=0.5)
    final_convex, convex_rerank_ms = timed(rerank, query, convex[:RERANK_DEPTH], docs, judge, k=TOP_K)

    no_bm25, no_bm25_ms = timed(rerank, query, dense[:RERANK_DEPTH], docs, judge, k=TOP_K)
    final_exact, exact_rerank_ms = timed(rerank, query, hybrid[:RERANK_DEPTH], docs, judge, k=TOP_K)

    rankings = {
        "BM25": bm25[:TOP_K],
        "Dense": exact[:TOP_K],
        "Hybrid": hybrid[:TOP_K],
        "Final": final,
        "No reranker": bm25_ivf[:TOP_K],
        "Convex fusion": final_convex,
        "No BM25": no_bm25,
        "Final exact": final_exact,
    }

    timings = {
        "BM25": to_dict(lexical=bm25_ms),
        "Dense": to_dict(encoding=query_ms, vector=exact_ms),
        "Hybrid": to_dict(encoding=query_ms, lexical=bm25_ms, vector=exact_ms, fusion=hybrid_ms),
        "Final": to_dict(encoding=query_ms, lexical=bm25_ms, vector=ivf_ms, fusion=rrf_ms, reranking=final_ms),
        "No reranker": to_dict(encoding=query_ms, lexical=bm25_ms, vector=ivf_ms, fusion=rrf_ms),
        "Convex fusion": to_dict(encoding=query_ms, lexical=bm25_ms, vector=ivf_ms, fusion=convex_ms, reranking=convex_rerank_ms),
        "No BM25": to_dict(encoding=query_ms, vector=ivf_ms, reranking=no_bm25_ms),
        "Final exact": to_dict(encoding=query_ms, lexical=bm25_ms, vector=exact_ms, fusion=hybrid_ms, reranking=exact_rerank_ms),
    }
    return rankings, timings


def run_experiments(queries, docs, index, model, judge):
    runs = {}
    timings = {}
    query_ids = sorted(queries)
    query_vectors = []

    for qid in query_ids:
        print(f"Запрос: {qid}", flush=True)
        vectors, encoding_ms = timed(get_embedings, model, [queries[qid]])
        query_vector = vectors[0]
        query_vectors.append(query_vector)
        rankings, times = search(queries[qid], query_vector, docs, index, judge, only_result=True, query_ms=encoding_ms)

        for method, ranking in rankings.items():
            runs.setdefault(method, {})[qid] = ranking
            timings.setdefault(method, {})[qid] = times[method]

    return runs, np.asarray(query_vectors), timings


def mean_timings(timings):
    rows = []
    for method, query_times in timings.items():
        values = list(query_times.values())
        totals = [sum(t.values()) for t in values]
        row = {
            "method": method,
            "mean": float(np.mean(totals)),
            "median": float(np.median(totals)),
        }
        for metod in values[0]:
            row[f"{metod}_ms"] = float(np.mean([t[metod] for t in values]))
        rows.append(row)
    return rows


def make_pool(runs, queries, docs, qrels, filename):
    path = RESULTS / filename

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance", "query", "text"])

        for qid in sorted(queries):
            candidates = set(qrels.get(qid, {}))
            for rankings in runs.values():
                candidates.update(rankings[qid])

            for doc in sorted(candidates):
                rel = qrels.get(qid, {}).get(doc, "")
                writer.writerow([qid, doc, rel, queries[qid], " ".join(docs[doc].split())])

    print(f"Пул для ручной разметки: {path}")


def check_rels(runs, queries, qrels):
    for qid in queries:
        for method, rankings in runs.items():
            judged = qrels.get(qid, {})
            missing = set(rankings[qid]) - judged.keys()
            if missing:
                raise ValueError(f"{qid}, {method}: не размечено {len(missing)} документов")


def save_table(filename, rows):
    with (RESULTS / filename).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


def baseline(docs, queries):
    index = build_index(docs)
    rankings = {qid: bm25_search(index, query, k=TOP_K) for qid, query in queries.items()}

    if not (DATA / "qrels.tsv").exists():
        make_pool({"BM25": rankings}, queries, docs, {}, "bm25_pool.tsv")
    else:
        qrels = load_qrels()
        check_rels({"BM25": rankings}, queries, qrels)
        overall, per_query = evaluate_rankings(rankings, qrels, k=TOP_K)
        save_table("baseline.csv", [{"method": "BM25", **overall}])


def evaluate(queries, docs, qrels, index, model, judge):
    runs, query_vectors, timings = run_experiments(queries, docs, index, model, judge)

    rows = []
    scores = {}
    for method, rankings in runs.items():
        overall, per_query = evaluate_rankings(rankings, qrels, k=TOP_K)
        rows.append({"method": method, **overall})
        scores[method] = per_query

    save_table("metrics.csv", rows)
    timing_rows = mean_timings(timings)
    save_table("timings.csv", timing_rows)

    ivf_rows = compare_ivf(index["vectors"], index["doc_ids"], query_vectors, index["ivf"], k=TOP_K)
    save_table("ivf.csv", ivf_rows)

    qids = sorted(qrels)
    final = [scores["Final"][q][f"nDCG@{TOP_K}"] for q in qids]
    bm25 = [scores["BM25"][q][f"nDCG@{TOP_K}"] for q in qids]
    significance = paired_significance(final, bm25)
    print(significance)

    info = {"device": str(model.device), "seed": SEED, "queries": len(queries),
            "timing": "sum of measured stages, single-query encoding; no index build/model loading"}
    for name, value in [("rankings.json", runs), ("per_query.json", scores),
                        ("significance.json", significance), ("query_timings.json", timings),
                        ("experiment_info.json", info)]:
        with (RESULTS / name).open("w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)

    save_plots(RESULTS, rows, timing_rows, ivf_rows, scores)


def main():
    parser = argparse.ArgumentParser(description="Search project")
    parser.add_argument("mode", choices=["build", "search", "baseline", "pool", "evaluate"])
    parser.add_argument("query", nargs="*", help="Запрос для режима search")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    docs = load_corpus()
    RESULTS.mkdir(exist_ok=True)

    if args.mode in ("baseline", "pool", "evaluate"):
        queries = load_queries()
    if args.mode == "baseline":
        baseline(docs, queries)
        return

    if args.mode == "evaluate":
        qrels = load_qrels()
        if set(qrels) != set(queries):
            raise ValueError("В qrels.tsv должны присутствовать все запросы")

    torch.manual_seed(SEED)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=args.device)
    index = load_index(docs, model, rebuild=args.mode in ("build", "evaluate"))

    if args.mode == "build":
        return

    judge = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=args.device)
    if args.mode == "search":
        if args.query:
            query = " ".join(args.query)
            vector = get_embedings(model, [query])[0]
            ranking = search(query, vector, docs, index, judge)
            for rank, doc in enumerate(ranking, 1):
                print(f"{rank}. [{doc}]")
        else:
            while True:
                query = input("\nЗапрос: ").strip()
                if not query:
                    break
                vector = get_embedings(model, [query])[0]
                ranking = search(query, vector, docs, index, judge)
                for rank, doc in enumerate(ranking, 1):
                    print(f"{rank}. [{doc}]")

    elif args.mode == "pool":
        runs, v, timings = run_experiments(queries, docs, index, model, judge)
        qrels = load_qrels() if (DATA / "qrels.tsv").exists() else {}
        make_pool(runs, queries, docs, qrels, "pool.tsv")

    elif args.mode == "evaluate":
        evaluate(queries, docs, qrels, index, model, judge)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyboardInterrupt) as error:
        raise SystemExit(str(error))
