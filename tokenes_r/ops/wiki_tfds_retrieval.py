"""Accept the TFDS G1 index by retrieving once for every frozen question."""

import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from ..data import QUESTION_FIELDS, question_key
from ..g1_retrieval import LIMIT, read_sample, search_hits
from ..storage import config_id, export_json, open_run
from .wiki_tfds_build import FINAL, check_index_files
from .wiki_tfds_download import SNAPSHOT, VERSION, sha256
from .wiki_verify import BM25_B, BM25_K1, percentiles


def retrieve(root, diagnostic, resume):
    sample, questions = read_sample(diagnostic)
    index = root / FINAL
    identity = json.loads((index / "identity.json").read_bytes())
    coverage = diagnostic / "coverage_gate.json"
    if (identity["coverage_gate_sha256"] != sha256(coverage)
            or identity["corpus"] != f"tfds-data/wikipedia/{SNAPSHOT}/{VERSION}"
            or identity["source_sha256_manifest"] != sha256(root / "source-sha256.txt")
            or json.loads(coverage.read_bytes())["questions_sha256"] != sample["questions_sha256"]
            or version("pyserini") != "1.2.0"):
        raise ValueError("Unexpected source, gate, index or Pyserini version")
    check_index_files(index)
    output = diagnostic / "bm25"
    config = dict(questions_sha256=sample["questions_sha256"], corpus=identity["corpus"],
                  index_path=str(index / "index"), index_documents=identity["documents"],
                  coverage_gate_sha256=identity["coverage_gate_sha256"],
                  index_manifest_sha256=sha256(index / "index.sha256"),
                  engine="Pyserini LuceneSearcher", analyzer="default English", k1=BM25_K1,
                  b=BM25_B, top_k=LIMIT, python=platform.python_version(), pyserini=version("pyserini"),
                  source_sha256=sha256(Path(__file__)))
    manifest = dict(run_id=diagnostic.name, config_id=config_id(config), config=config)
    with open_run(output, manifest, resume) as (journal, manifest):
        export_json(output / "manifest.json", manifest)
        saved = journal.latest("retrieval")
        pending = [q for q in questions if saved.get(question_key(q), {}).get("status") != "ok"]
        if pending:
            # Pyserini imports the optional OpenAI encoder. Queries use only the local index.
            os.environ.update(OPENAI_API_KEY="local-bm25-placeholder", OPENAI_ORG_KEY="local-bm25-placeholder",
                              OPENAI_BASE_URL="http://127.0.0.1:9")
            from pyserini.search.lucene import LuceneSearcher

            searcher = LuceneSearcher(config["index_path"])
            try:
                if searcher.num_docs != identity["documents"]:
                    raise ValueError("Pyserini document count differs from the verified index")
                searcher.set_bm25(BM25_K1, BM25_B)
                search_hits(searcher, "Who founded the Royal Society?")
                for question in pending:
                    key = question_key(question)
                    start = perf_counter()
                    try:
                        hits = search_hits(searcher, question["question"])
                        if any(not hit["id"].startswith(SNAPSHOT + ":") for hit in hits):
                            raise ValueError("Unexpected stored passage snapshot")
                        status, error = "ok", None
                    except Exception as exc:
                        hits, status, error = None, "retrieval_error", f"{type(exc).__name__}: {exc}"
                        print(f"{key}: {error}", flush=True)
                    journal.append("retrieval", key, dict(zip(QUESTION_FIELDS, key),
                        config_id=manifest["config_id"], source="pyserini-local", status=status,
                        error=error, hits=hits, retrieval_seconds=perf_counter() - start))
            finally:
                searcher.close()
        saved = journal.latest("retrieval")
        rows = [saved[question_key(q)] for q in questions if question_key(q) in saved]
        export_json(output / "retrieval.jsonl", rows, lines=True)
        print(f"Recorded {len(pending)} new rows", flush=True)
    successes = [row for row in rows if row["status"] == "ok"]
    if len(rows) != len(saved) or len(successes) != len(questions):
        raise SystemExit(2)
    timings = [row["retrieval_seconds"] * 1000 for row in successes]
    summary = dict(queries=len(questions), accepted_queries=len(successes), hits=LIMIT * len(successes),
                   k1=BM25_K1, b=BM25_B, search_plus_raw_ms=percentiles(timings),
                   search_plus_raw_qps=1000 * len(timings) / sum(timings),
                   index_manifest_sha256=config["index_manifest_sha256"],
                   retrieval_sha256=sha256(output / "retrieval.jsonl"))
    export_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    retrieve(args.root.resolve(), args.diagnostic.resolve(), args.resume)
