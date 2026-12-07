"""Seed a fresh 14B deployment retry with verified P2 inputs and 7B observations."""

import argparse
from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3

from tokenes_r.storage import Journal, config_id, export_json, open_run


def seed(source, output, release):
    with closing(sqlite3.connect((source / "run.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        manifest_text, = db.execute("SELECT manifest FROM run WHERE singleton = 1").fetchone()
        manifest = json.loads(manifest_text)
        old = Journal(db)
        retrieval = old.latest("retrieval")
        seven_b = {key: row for key, row in old.latest("prediction").items() if row["reader"] == "7b"}
        reader = manifest["config"]["generation"]["readers"]["14b"]
        if release == reader["release"] or config_id(manifest["config"]) != manifest["config_id"]:
            raise ValueError("Expected a valid source manifest and a distinct 14B release")
        expected_qids = set(manifest["config"]["data"]["qids"])
        if (len(expected_qids) != 5 or {key[2] for key in retrieval} != expected_qids
                or len(retrieval) != 5 or len(old.history("retrieval")) != 5
                or any(row["status"] != "ok" or row["attempt"] != 1 for row in retrieval.values())):
            raise ValueError("Expected one successful source retrieval for each of the five P2 questions")
        expected = {(*key, "7b", 8, order) for key in retrieval for order in range(4)}
        if set(seven_b) != expected or any(
            row["status"] != "ok" or row["token_check"] != "match" or row["attempt"] != 1
            for row in seven_b.values()
        ):
            raise ValueError("Expected twenty validated 7B observations in the source run")

    questions = list(load_jsonl(source / "questions.jsonl"))
    if [row["qid"] for row in questions] != manifest["config"]["data"]["qids"]:
        raise ValueError("The source question export differs from the manifest")
    diagnostic_dir = source / "diagnostics"
    diagnostic_files = [diagnostic_dir / f"7b-{kind}.json" for kind in ("request", "response")]
    diagnostic = json.loads(diagnostic_files[1].read_text())
    if diagnostic.get("reader") != "7b" or diagnostic.get("status") != "ok":
        raise ValueError("Expected the successful standalone source 7B diagnosis")
    new = deepcopy(manifest)
    new["run_id"] = output.name
    new["config"]["generation"]["readers"]["14b"]["release"] = release
    new["config_id"] = config_id(new["config"])
    provenance = {"source_run_id": manifest["run_id"], "source_config_id": manifest["config_id"]}
    new["reuse"] = dict(provenance, retrieval_count=5, reader_7b_count=20, diagnostic_7b_count=1)
    with open_run(output, new, resume=False) as (journal, saved):
        for kind, rows in (("retrieval", retrieval), ("prediction", seven_b)):
            for key, row in rows.items():
                imported = dict(row, **provenance, run_id=saved["run_id"], config_id=saved["config_id"])
                imported.pop("attempt")
                journal.append(kind, key, imported)
        export_json(output / "manifest.json", saved)
        export_json(output / "questions.jsonl", questions, lines=True)
        (output / "diagnostics").mkdir()
        for file in diagnostic_files:
            shutil.copy2(file, output / "diagnostics" / file.name)
    return new["config_id"]


def load_jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--release-14b", required=True)
    args = parser.parse_args()
    print(seed(args.source, args.output, args.release_14b))


if __name__ == "__main__":
    main()
