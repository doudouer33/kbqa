"""Validate corpus manifests and benchmark G1's local top-64 retrieval."""

import argparse
import json
import math
import os
import re
from pathlib import Path
from time import perf_counter


SOURCE_ARTICLES = 6_407_814
SHARD_COUNT = 41
PASSAGE_ID = re.compile(r"(?:20231101|20230601)\.en:([0-9]+):[0-9]{6}")
BM25_K1 = 0.9
BM25_B = 0.4


def audit_corpus(root, unique_articles):
    sources = [line.split("\t") for line in (root / "sources.tsv").read_text().splitlines()]
    manifests = []
    for digest, length, relative in sources:
        name = Path(relative).stem
        raw = root / "raw" / Path(relative).name
        shard = root / "passages" / name
        manifest = json.loads((shard / "manifest.json").read_text())
        if raw.stat().st_size != int(length) or manifest["source_sha256"] != digest:
            raise ValueError(f"Source identity mismatch: {name}")
        if (shard / "collection/passages.jsonl").stat().st_size != manifest["passage_bytes"]:
            raise ValueError(f"Collection size mismatch: {name}")
        manifests.append(manifest)
    totals = {
        key: sum(manifest[key] for manifest in manifests)
        for key in ("articles", "empty_articles", "passages", "short_passages", "words", "passage_bytes")
    }
    if len(manifests) != SHARD_COUNT or totals["articles"] != unique_articles or unique_articles != SOURCE_ARTICLES:
        raise ValueError(f"Expected {SHARD_COUNT} shards with {SOURCE_ARTICLES} unique articles: {totals}")
    if not 100 * (totals["passages"] - totals["short_passages"]) <= totals["words"] <= 100 * totals["passages"]:
        raise ValueError(f"Passage counts and word totals disagree: {totals}")
    return {
        "source_shards": len(manifests),
        "source_bytes": sum(int(length) for _, length, _ in sources),
        "unique_articles": unique_articles,
        **totals,
        "mean_words_per_passage": totals["words"] / totals["passages"],
    }


def percentiles(values):
    values = sorted(values)
    return {
        f"p{p}": round(values[math.ceil(p / 100 * len(values)) - 1], 3)
        for p in (50, 95, 99)
    }


def benchmark(index, expected_docs, questions, output_dir):
    # Pyserini imports its optional OpenAI encoder alongside the local searcher.
    os.environ.update(
        OPENAI_API_KEY="local-bm25-placeholder",
        OPENAI_ORG_KEY="local-bm25-placeholder",
        OPENAI_BASE_URL="http://127.0.0.1:9",
    )
    from pyserini.search.lucene import LuceneSearcher

    train = [json.loads(line) for line in questions.read_text().splitlines()]
    if len(train) != 200 or len({row["qid"] for row in train}) != 200:
        raise ValueError("Expected the 200 frozen HotpotQA training questions")
    if any(row["dataset"] != "hotpotqa" or row["split"] != "train" for row in train):
        raise ValueError("Benchmark requires the training split")

    start = perf_counter()
    searcher = LuceneSearcher(str(index))
    try:
        if searcher.num_docs != expected_docs:
            raise ValueError(f"Pyserini opened {searcher.num_docs} documents, expected {expected_docs}")
        searcher.set_bm25(BM25_K1, BM25_B)
        open_seconds = perf_counter() - start
        warmup = searcher.search("Who founded the Royal Society?", k=64)
        if len(warmup) != 64:
            raise ValueError(f"Warmup returned {len(warmup)} results")
        timings = []
        with (output_dir / "retrieval.jsonl").open("w", encoding="utf-8") as records:
            for row in train:
                start = perf_counter()
                hits = searcher.search(row["question"], k=64)
                search_ms = (perf_counter() - start) * 1000
                if len(hits) != 64 or len({hit.docid for hit in hits}) != 64:
                    raise ValueError(f"Incomplete or duplicate top-64 for {row['qid']}")
                results = []
                previous_score = math.inf
                for rank, hit in enumerate(hits, start=1):
                    raw = json.loads(searcher.doc(hit.docid).raw())
                    match = PASSAGE_ID.fullmatch(hit.docid)
                    score = float(hit.score)
                    if (
                        not match or not hit.docid.startswith("20231101.en:")
                        or raw["id"] != hit.docid or raw["article_id"] != match[1]
                        or not raw["title"] or not raw["url"] or not 1 <= len(raw["contents"].split()) <= 100
                        or not math.isfinite(score) or score > previous_score
                    ):
                        raise ValueError(f"Invalid rank, score or stored record for {row['qid']} at {rank}")
                    previous_score = score
                    results.append({**raw, "rank": rank, "score": score})
                fetch_ms = (perf_counter() - start) * 1000
                timings.append((search_ms, fetch_ms))
                records.write(json.dumps({"qid": row["qid"], "hits": results}, ensure_ascii=False) + "\n")
    finally:
        searcher.close()

    return {
        "workload": "frozen-p3-hotpotqa-train",
        "queries": len(timings),
        "hits": 64 * len(timings),
        "k1": BM25_K1,
        "b": BM25_B,
        "searcher_open_seconds": open_seconds,
        "search_ms": percentiles([search for search, _ in timings]),
        "search_plus_raw_ms": percentiles([total for _, total in timings]),
        "search_plus_raw_qps": 1000 * len(timings) / sum(total for _, total in timings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    corpus = commands.add_parser("corpus")
    corpus.add_argument("root", type=Path)
    corpus.add_argument("unique_articles", type=int)
    query = commands.add_parser("benchmark")
    query.add_argument("index", type=Path)
    query.add_argument("documents", type=int)
    query.add_argument("questions", type=Path)
    query.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.command == "corpus":
        summary = audit_corpus(args.root, args.unique_articles)
    else:
        summary = benchmark(args.index, args.documents, args.questions, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
