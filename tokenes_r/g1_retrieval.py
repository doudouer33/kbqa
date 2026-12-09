"""Read the accepted G1 index once per question and export the fixed top-64."""

import argparse
import json
import math
import os
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .data import QUESTION_FIELDS, question_key
from .frames_gate0 import sha256
from .g1_samples import HOT_P3_SHA, jsonl
from .ops.wiki_verify import BM25_B, BM25_K1, PASSAGE_ID
from .storage import config_id, export_json, open_run


KS = (0, 1, 2, 4, 8, 16, 32, 64)
LIMIT = KS[-1]
INDEX_SHA = "2b678825a37332398cc762abe7a9b4b29e4ae312b2b63939228b5931a2fbe994"
HOT_RETRIEVAL_SHA = "103a4ae2d4649eb53a7e241efca5133f8cf79c2f5d809c63917972207e6fdca2"
DOCUMENTS = 34_113_570


def read_sample(path):
    sample = json.loads((path / "samples.json").read_text())
    questions_path = path / "questions.jsonl"
    if sha256(questions_path) != sample["questions_sha256"]:
        raise ValueError("Frozen question file has changed")
    questions = list(jsonl(questions_path))
    counts = Counter(q["dataset"] for q in questions)
    if (len({question_key(q) for q in questions}) != 1000
            or counts != dict.fromkeys(("nq", "triviaqa", "hotpotqa", "musique", "frames"), 200)):
        raise ValueError("Expected five frozen sets of 200 questions")
    for dataset, source in sample["sources"].items():
        rows = [q for q in questions if q["dataset"] == dataset]
        if ([q["qid"] for q in rows] != source["qids"]
                or {q["split"] for q in rows} != {"dev" if dataset == "frames" else "train"}):
            raise ValueError(f"Unexpected sample keys for {dataset}")
    return sample, questions


def validate_hits(hits):
    if len(hits) != LIMIT or len({h["id"] for h in hits}) != LIMIT:
        raise ValueError("Expected 64 distinct passage IDs")
    previous_score = math.inf
    for rank, hit in enumerate(hits, 1):
        match = PASSAGE_ID.fullmatch(hit["id"])
        score = hit["score"]
        if (hit["rank"] != rank or not match or match[1] != hit["article_id"]
                or not hit["title"].strip() or not hit["url"] or not 1 <= len(hit["text"].split()) <= 100
                or not math.isfinite(score) or score > previous_score):
            raise ValueError(f"Invalid stored hit at rank {rank}")
        previous_score = score


def reader_prefix(row, k):
    """Pass frozen BM25 paragraphs directly to the V4 prompt without reordering."""
    if k not in KS or row["status"] != "ok":
        raise ValueError("Reader requires an accepted prefix and budget")
    validate_hits(row["hits"])
    return row["hits"][:k]


def as_reader_hits(hits):
    prepared = []
    for hit in hits:
        row = dict(hit)
        row["text"] = row.pop("contents")
        prepared.append(row)
    validate_hits(prepared)
    return prepared


def search_hits(searcher, prompt):
    rows = []
    for rank, hit in enumerate(searcher.search(prompt, k=LIMIT), 1):
        raw = json.loads(searcher.doc(hit.docid).raw())
        if raw["id"] != hit.docid:
            raise ValueError(f"Stored document ID disagrees at rank {rank}")
        rows.append(dict(raw, rank=rank, score=float(hit.score)))
    return as_reader_hits(rows)


def retrieve(args):
    sample, questions = read_sample(args.sample)
    index = args.wiki / "natural-v1"
    accepted = args.wiki / "top64-v1"
    hot_source = accepted / "retrieval.jsonl"
    if (sha256(index / "index.sha256") != INDEX_SHA or sha256(hot_source) != HOT_RETRIEVAL_SHA
            or (accepted / "index-manifest.sha256").read_text().strip() != INDEX_SHA
            or (accepted / "questions.sha256").read_text().split()[0] != HOT_P3_SHA):
        raise ValueError("Index or accepted HotpotQA cache identity mismatch")
    hot = list(jsonl(hot_source))
    if [row["qid"] for row in hot] != sample["sources"]["hotpotqa"]["qids"]:
        raise ValueError("HotpotQA query keys do not match the accepted cache")
    hot = {row["qid"]: as_reader_hits(row["hits"]) for row in hot}
    config = dict(questions_sha256=sample["questions_sha256"], index_manifest_sha256=INDEX_SHA,
                  index_documents=DOCUMENTS, index_path=str(index / "index"),
                  corpus="wikimedia/wikipedia/20231101.en@b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                  hotpot_accepted_cache_sha256=HOT_RETRIEVAL_SHA, engine="Pyserini LuceneSearcher",
                  analyzer="default English", k1=BM25_K1, b=BM25_B, top_k=LIMIT,
                  python=platform.python_version(), pyserini=version("pyserini"),
                  source_sha256=sha256(Path(__file__)))
    manifest = dict(run_id=args.output.name, config_id=config_id(config), config=config)
    with open_run(args.output, manifest, args.resume) as (journal, manifest):
        export_json(args.output / "manifest.json", manifest)
        saved = journal.latest("retrieval")
        pending = [q for q in questions if question_key(q) not in saved]
        searcher = None
        try:
            if any(q["dataset"] != "hotpotqa" for q in pending):
                # The optional OpenAI encoder is imported by Pyserini. Search remains local.
                os.environ.update(OPENAI_API_KEY="local-bm25-placeholder", OPENAI_ORG_KEY="local-bm25-placeholder",
                                  OPENAI_BASE_URL="http://127.0.0.1:9")
                from pyserini.search.lucene import LuceneSearcher

                searcher = LuceneSearcher(str(index / "index"))
                if searcher.num_docs != DOCUMENTS or config["pyserini"] != "1.2.0":
                    raise ValueError("Unexpected accepted index or Pyserini version")
                searcher.set_bm25(BM25_K1, BM25_B)
            for q in pending:
                key = question_key(q)
                imported = q["dataset"] == "hotpotqa"
                start = perf_counter()
                try:
                    hits = hot[q["qid"]] if imported else search_hits(searcher, q["question"])
                    status, error = "ok", None
                except Exception as exc:
                    hits, status, error = None, "retrieval_error", f"{type(exc).__name__}: {exc}"
                journal.append("retrieval", key, dict(
                    zip(QUESTION_FIELDS, key), config_id=manifest["config_id"],
                    source="accepted-top64-v1" if imported else "pyserini-local", status=status,
                    error=error, hits=hits, retrieval_seconds=None if imported else perf_counter() - start,
                ))
                if status != "ok":
                    print(f"{key} {error}", flush=True)
            print(f"Recorded {len(pending)} new rows", flush=True)
        finally:
            if searcher is not None:
                searcher.close()
            saved = journal.latest("retrieval")
            export_json(args.output / "retrieval.jsonl", (saved[question_key(q)] for q in questions
                                                         if question_key(q) in saved), lines=True)
    if len(saved) != len(questions) or any(row["status"] != "ok" for row in saved.values()):
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sample", "wiki", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    retrieve(parser.parse_args())


if __name__ == "__main__":
    main()
