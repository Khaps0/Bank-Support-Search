import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_plots(results, metrics, timings, ivf, per_query):
    methods = [row["method"] for row in metrics]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)

    for ax, metric in zip(axes, ["nDCG@10", "MAP", "MRR"]):
        values = [row[metric] for row in metrics]
        bars = ax.barh(methods, values)
        ax.bar_label(bars, fmt="%.3f")
        ax.set_title(metric)
        ax.set_xlim(0, 1.1)

    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(results / "quality.png", dpi=150)
    plt.close(fig)


    ann = ivf[1:]
    scanned = [row["scanned"] * 100 for row in ann]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(scanned, [row["recall@10"] for row in ann], "o-", label="IVF")
    axes[0].axhline(1, linestyle="--", color="gray", label="Exact")
    axes[0].set_title("Recall vs scanned documents")
    axes[0].set_ylabel("Recall@10")

    axes[1].plot(scanned, [row["mean_ms"] for row in ann], "o-", label="IVF")
    axes[1].axhline(ivf[0]["mean_ms"], linestyle="--", color="gray", label="Exact")
    axes[1].set_title("Search time vs scanned documents")
    axes[1].set_ylabel("Time, ms")

    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100])
        ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
        ax.set_xlabel("Scanned documents, %")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(results / "ivf_compare.png", dpi=150)
    plt.close(fig)

    diffs = []

    for qid in per_query["Final"]:
        final = per_query["Final"][qid]["nDCG@10"]
        bm25 = per_query["BM25"][qid]["nDCG@10"]
        diffs.append((qid, final - bm25))

    diffs.sort(key=lambda x: x[1])

    qids = [qid for qid, value in diffs]
    values = [value for qid, value in diffs]
    colors = ["green" if value >= 0 else "red" for value in values]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.barh(qids, values, color=colors)
    ax.axvline(0, color="black")
    ax.set_xlabel("Final - BM25 по nDCG@10")
    ax.set_ylabel("Query ID")

    fig.tight_layout()
    fig.savefig(results / "query_diffs.png", dpi=150)
    plt.close(fig)