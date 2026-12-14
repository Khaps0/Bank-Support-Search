import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent
SEED = 20260605

BANKING = re.compile(
    r"\b(?:banks?|banking|credit cards?|debit cards?|credit scores?|"
    r"checking accounts?|savings accounts?|atms?|overdrafts?|direct deposits?|"
    r"bank transfers?|wire transfers?|interest rates?|loans?|mortgages?|"
    r"chargebacks?|refunds?|cash withdrawals?|money transfers?)\b",
    re.I,
)

QUERY_IDS = ("549 559 620 687 810 859 1871 2306 2801 3829 3888 3995 4700 5172 5196 5460 5511 5782 6131 6146").split()


def download():
    if len(sys.argv) > 1:
        data = Path(sys.argv[1]).read_bytes()
    else:
        with urlopen("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip", timeout=180) as response:
            data = response.read()
    return zipfile.ZipFile(io.BytesIO(data))


if __name__ == "__main__":
    with download() as archive:
        docs = {}
        seen = set()
        for line in archive.open("fiqa/corpus.jsonl"):
            row = json.loads(line)
            text = row["text"]
            if not 20 <= len(text.split()) <= 180 or not BANKING.search(text):
                continue
            norm = " ".join(text.lower().split())
            if norm in seen:
                continue
            seen.add(norm)
            docs[row["_id"]] = text

        all_queries = {row["_id"]: row["text"] for row in map(json.loads, archive.open("fiqa/queries.jsonl"))}
        queries = {qid: all_queries[qid] for qid in QUERY_IDS}
        covered = set()
        with archive.open("fiqa/qrels/test.tsv") as file:
            for row in csv.DictReader(io.TextIOWrapper(file), delimiter="\t"):
                if row["corpus-id"] in docs:
                    covered.add(row["query-id"])

    with (DATA / "corpus.jsonl").open("w", encoding="utf-8") as file:
        for doc_id, text in sorted(docs.items()):
            file.write(json.dumps({"doc_id": doc_id, "text": text}, ensure_ascii=False) + "\n")

    with (DATA / "queries.json").open("w", encoding="utf-8") as file:
        json.dump(queries, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"Документов-ответов: {len(docs)}; запросов: {len(queries)}.")
