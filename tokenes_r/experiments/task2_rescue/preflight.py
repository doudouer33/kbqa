"""Check historical manifests, query rows and resources without running any old pipeline."""
import os
import platform
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import numpy as np

from ...storage import config_id
from .common import (CACHE, OLD, LC, G1, G2, ROOT, READER, STRING, MODEL, INDEX, JAR,
                     MAPPING, git, implementation, read, require, roots, seal, sealed,
                     sha, stamp, verify, table)
from .config import specification

CONFIG = ROOT / "results/multitask/config.json"
G2_MANIFEST = G2 / "run1/manifest.json"


def inputs():
    g2 = read(G2_MANIFEST)
    manifests = [OLD/"manifest.json", LC/"reader/manifest.json", G1/"bm25/manifest.json",
                 LC/"bm25/manifest.json"]
    for path in manifests:
        m = read(path)
        require(m["config_id"] == config_id(m["config"]), path)
    old, new, bm, added = [read(x)["config"] for x in manifests]
    for k in ("reader_config_id", "generation", "scoring_policy", "prompt", "deployment_sha256",
              "workers", "seed"):
        require(old[k] == new[k], k)
    require(old["reader_config_id"] == READER and old["prompt"]["version"] == "reader-en-v6"
            and old["generation"]["readers"]["14b"]["model"] == "Qwen2.5-14B-Instruct"
            and old["workers"] == 1 and old["generation"]["decode"]["temperature"] == 0, "Reader")
    require(all(added[k] == v for k, v in bm.items() if k not in ("questions_sha256", "source_sha256"))
            and bm["index_manifest_sha256"] == INDEX and bm["index_documents"] == 35999505
            and bm["corpus"] == "tfds-data/wikipedia/20230601.en/1.0.0" and bm["top_k"] == 64
            and bm["analyzer"] == "default English" and bm["k1"] == .9 and bm["b"] == .4, "index")
    expected = {}

    def expect(p, h, source):
        if p in expected:
            require(h == expected[p][0], f"conflicting manifest for {p}")
            expected[p][1].append(source)
        else:
            expected[p] = h, [source]

    for p, h in read(CONFIG)["inputs"].items():
        # The two unused historical OOF/summary files never enter the new run.
        if Path(p) in (OLD/"predictions.jsonl", MAPPING, STRING, LC/"observed.npz",
                       LC/"features.npz", G2/"features.npz"):
            expect(Path(p), h, "multitask")
    for p, h in g2["inputs"].items():
        if not p.endswith("judge_scores.jsonl"):
            expect(Path(p), h, "G2 manifest")
    expect(G2/"features.npz", g2["features"], "G2 features")
    for p, h in new["inputs"].items():
        expect(LC/p, h, "added reader")
    for line in (G1/"artifacts.sha256").read_text().splitlines():
        h, p = line.split()
        if p in ("samples.json", "questions.jsonl", "article_coverage.jsonl", "coverage_gate.json",
                 "article_coverage_manifest.json", "per_question_coverage.jsonl", "summary.json",
                 "bm25/manifest.json", "bm25/summary.json", "bm25/retrieval.jsonl"):
            expect(G1/p, h, "G1 artifacts")
    expect(OLD/"questions.jsonl", read(LC/"samples.json")["excluded_sha256"], "exclusion")
    expect(LC/"reader/predictions.jsonl", read(LC/"reader/summary.json")["sha256"], "reader export")
    for base, retriever, question in [(G1, bm, OLD), (LC, added, LC)]:
        expect(question/"questions.jsonl", read(base/"samples.json")["questions_sha256"], "sample")
        expect(question/"questions.jsonl", retriever["questions_sha256"], "BM25")
    for path in [G2_MANIFEST, CONFIG, G1/"artifacts.sha256", LC/"reader/manifest.json",
                 LC/"reader/summary.json", LC/"labels.npz", OLD/"run.sqlite3",
                 LC/"reader/run.sqlite3", OLD/"input_profile.json", LC/"reader/input_profile.json"]:
        expected.setdefault(path, (None, ["local identity"]))
    require(len([p for p, (_, s) in expected.items() if "multitask" in s]) == 6, "input list")
    return expected


def environment():
    return dict(python=platform.python_version(), **{p: version(p) for p in (
        "numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "torch", "transformers",
        "tokenizers", "ujson", "pillow")})


def encoder():
    files = read(G2_MANIFEST)["encoder"]
    require(files["pytorch_model.bin"] == MODEL, "encoder SHA")
    path = Path(os.environ["BGE_MODEL"])
    require(not (path/"model.safetensors").exists(), "ambiguous weights")
    for name, h in files.items():
        verify(path/name, h)
    return files


def run_preflight(work):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("HF_HUB_OFFLINE") == "1",
            "set CPU-only and offline environment")
    subprocess.run(["git", "merge-base", "--is-ancestor",
                    "faa68734c868013fbc890e6ab16c8227e9b95b86", "HEAD"], check=True)
    subprocess.run(["git", "check-ignore", "-q", str(work/"sample")], check=True)
    start = stamp()
    records = []
    for path, (expected, source) in inputs().items():
        h = sha(path)
        require(expected is None or h == expected, f"historical SHA mismatch: {path}")
        if path.suffix == ".jsonl":
            with path.open("rb") as f:
                count = sum(1 for _ in f)
        elif path.suffix == ".npz":
            with np.load(path) as data:
                count = len(data["keys" if "keys" in data else "x"])
        elif path.suffix == ".sqlite3":
            import sqlite3
            with sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True) as con:
                count = con.execute("SELECT count(*) FROM attempts").fetchone()[0]
        else:
            count = 1
        records.append(dict(path=str(path), bytes=path.stat().st_size, sha256=h, records=count,
                            source=" + ".join(source), access="read-only"))
    model = encoder()
    for b, q in ((G2, OLD), (LC, LC)):
        with np.load(b/"features.npz") as features:
            import json
            x = features["x"]
            require(json.loads(str(features["files"])) == model
                    and str(features["questions"]) == sha(q/"questions.jsonl")
                    and str(features["torch"]) == version("torch")
                    and str(features["transformers"]) == version("transformers"), "query provenance")
            require(x.shape == (1000, 1024) and np.isfinite(x).all()
                    and np.max(abs(np.linalg.norm(x, axis=1) - 1)) < 1e-5, "query vectors")
    cfg = read(G1/"bm25/manifest.json")["config"]
    idx = Path(cfg["index_path"]).parent
    info = {}
    try:
        verify(idx/"index.sha256", INDEX)
        verify(Path(os.environ["ANSERINI_JAR"]), JAR)
        identity = read(idx/"identity.json")
        require(identity["documents"] == cfg["index_documents"] and identity["corpus"] == cfg["corpus"],
                "Lucene identity")
        info.update(manifest=INDEX, jar=JAR, identity=sha(idx/"identity.json"),
                    documents=cfg["index_documents"], corpus=cfg["corpus"])
    except (OSError, KeyError, ValueError) as e:
        print("C resource blocked:", e)
    obj = dict(environment=environment(), files=records, encoder=model, index=info,
               implementation=implementation("preflight.py", "config.py"), spec=specification())
    lock = work/"preflight.json"
    if lock.exists():
        import json
        prior = sealed(lock)
        require(all(prior[k] == v for k, v in json.loads(json.dumps(obj)).items()), "preflight changed")
    else:
        table(work/"inputs.csv", records)
        seal(lock, dict(obj, git=git(), start=start, end=stamp()))
    print("Checked", len(records), "files. Preflight", sha(lock), "C resource", bool(info))


if __name__ == "__main__":
    run_preflight(roots(sys.argv[1])[0])
