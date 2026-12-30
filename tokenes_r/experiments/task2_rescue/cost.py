"""Cost denominators and clocks for stages that actually ran on CPU."""
from datetime import datetime
import platform
from pathlib import Path
import sys

import numpy as np

from .common import REPS, read, require, roots, save, sealed, sha, table, verify
from .config import GROUPS, REFERENCES
from .evaluate import export, read_csv


def duration(start, end):
    return (datetime.fromisoformat(end.strip())-datetime.fromisoformat(start.strip())).total_seconds()


def costs(work):
    basic = sealed(work/"features/basic.json")
    corpus = sealed(work/"features/corpus.json")
    dense = sealed(work/"features/dense.json")
    plan = sealed(work/"bge/plan.json")
    smoke = sealed(work/"bge/smoke.json")
    doc = sealed(work/"bge/complete.json")
    fields = dict(retrieval_calls=0, generation_calls=0, judge_calls=0, device="CPU")
    records = []

    def record(stage, n, unit, seconds, *, timing=None, sample_unit=None, peak=None, **more):
        clock = dict(p50_ms=None, p95_ms=None, samples=None)
        if timing is not None:
            clock = {k: timing[k] for k in clock}
        records.append(dict(stage=stage, n=n, unit=unit, seconds=seconds,
                            units_per_s=n/seconds if seconds else None,
                            sample_unit=sample_unit, **clock, peak_process_mib=peak, **fields, **more))

    record("Q_cache", 2000, "question", None, cache_hits=2000, precision="FP32",
           notes="Frozen query CLS reused. No new query inference except validation.")
    record("source_load", 2000, "question", basic["load_s"], peak=basic["peak_mib"],
           notes="File hash, key checks, retrieval parsing, text projection, Q load and length counts.")
    record("R_and_R65", 2000, "question", basic["R_s"], precision="FP64", threads=1,
           notes="Vectorized together. Excludes load, old R65 comparison and disk writes.")
    record("verify_index", len(sealed(work/"index_check.json")["files"]), "file", sealed(work/"index_check.json")["seconds"],
           notes="One-time read-only sha256sum. No search.")
    record("C_java", corpus["calls"], "distinct_term", corpus["total_seconds"],
           peak=corpus["peak_mib"], threads=2, cache_hits=corpus["cache_hits"],
           notes="Java startup, analyzer, docFreq cache, export and 20 leaf checks. JVM sees two CPUs.")
    record("C_lookup", 2000, "question", corpus["lookup"]["seconds"], timing=corpus["lookup"],
           sample_unit="question", cache_hits=corpus["cache_hits"], df_calls=corpus["calls"],
           notes="Subset of Java time. Includes analysis and cache lookups. Filesystem cache uncontrolled.")
    record("C_idf", 2000, "question", corpus["C"]["seconds"], timing=corpus["C"], sample_unit="question",
           precision="FP64", notes="Only Python IDF feature reduction from exported terms.")
    record("document_tokenize", plan["count"], "unique_text", plan["tokenizer"]["seconds"],
           timing=plan["tokenizer"], sample_unit="batch_up_to_256", peak=plan["peak_mib"],
           tokens=plan["tokens"], truncated=plan["trunc_unique"],
           notes="Right truncation at 512 including special tokens. No model inference.")
    record("BGE_validation", 1, "fixed_batch", smoke["batch_s"], precision="FP32",
           peak=smoke["peak_mib"], threads=smoke["threads"], notes="Second fixed batch of 16 only.")
    wall = duration(doc["start"], doc["end"])
    record("BGE_encode_wall", plan["count"], "unique_text", wall, timing=doc["batches"],
           sample_unit="batch_up_to_16", peak=doc["peak_mib"], workers=doc["workers"],
           threads=doc["threads"][0], precision="FP32", positions=basic["positions"],
           unique_passages=basic["unique_ids"], tokens=plan["tokens"], truncated=plan["trunc_unique"],
           cache_hits=basic["hits"], notes="First to last shard, includes gaps and saves between shards. "
           "Per-batch times are model forward and normalization, excluding warmup.")
    record("BGE_worker_sum", plan["count"], "unique_text", doc["batches"]["seconds"],
           precision="FP32", notes="Sum of forward batch seconds over both workers. Overlaps wall time.")
    launch = sorted((work/"logs").glob("encode-*/[0-9]*.start"))
    launch = [p for p in launch if duration(p.read_text(), doc["end"]) >= 0]
    if launch:
        end = [x.with_suffix(".end") for x in launch]
        if all(x.is_file() for x in end):
            first, last = min(x.read_text() for x in launch), max(x.read_text() for x in end)
            record("BGE_total_wall", plan["count"], "unique_text", duration(first, last),
                   precision="FP32", workers=doc["workers"], threads=doc["threads"][0],
                   notes="From worker launch to exit, including initialization, model hash, loading, "
                   "one warmup batch per worker and writes. Excludes tokenization and validation.")
    for block in ("D", "S"):
        record(block, 2000, "question", dense[block]["seconds"], timing=dense[block],
               sample_unit="question", peak=dense["peak_mib"], precision="FP64", threads=1,
               notes="In-memory block computation only. Peak includes common vectors and loading.")
    fits = read_csv(work/"fit/fits.csv")
    for name in [*GROUPS, *REFERENCES, "E4-shuffle"]:
        part = [r for r in fits if r["method"] == name]
        n_models = len(part)
        require(n_models == (100 if name == "E4-shuffle" else 5), "cost: model counts")
        for stage in ("prepare", "fit", "predict"):
            if name in REFERENCES and stage != "predict":
                continue
            times = np.array([float(r[stage+"_s"]) for r in part])
            clock = dict(samples=len(times), p50_ms=np.percentile(times, 50)*1000,
                         p95_ms=np.percentile(times, 95)*1000)
            n = sum(int(r["n_outer" if stage == "predict" else "n_train"]) for r in part)
            record(stage, n, "outer_row" if stage == "predict" else "training_row", times.sum(),
                   timing=clock, sample_unit="fold", method=name, precision="FP64", threads=1,
                   peak=max(float(x["peak_mib"]) for x in part),
                   notes="Fold batches. Prepare includes held-out scaling; fit excludes I/O and shuffling. "
                   "References include lookup. Peak is cumulative process high-water mark.")
    record("fit_job_wall", 145, "fold_method", duration(*[sealed(work/"fit/complete.json")[s]
           for s in ("start", "end")]), notes="All 135 LogisticRegression fits plus 10 reference lookups, "
           "including transformations, permutations and artifact writes.")
    evaluated = sealed(work/"evaluation/complete.json")
    record("evaluate_wall", REPS, "bootstrap_replicate", duration(evaluated["start"], evaluated["end"]),
           notes="All metrics, intervals, negative groups and table writes together. No retraining.")
    return records


def provenance(work, out):
    pf = sealed(work/"preflight.json")
    lock = sealed(work/"freeze.json")
    for name in ["preflight", "freeze"]:
        verify(work/f"{name}.json", read(work/f"{name}.sha256.json")["sha256"])
    # The frozen config contains relative paths and hashes only. No input rows, texts or scores.
    save(out/"frozen_config.json", lock)
    require(sha(out/"frozen_config.json") == sha(work/"freeze.json"), "lock identity")
    table(out/"inputs.csv", pf["files"])
    c = sealed(work/"features/corpus.json")
    idx = {k: c[k] for k in ("lucene", "analyzer", "field", "n", "indexed", "pyserini",
                              "term_reads", "cache_hits", "calls", "examples", "empty")}
    plan, doc = sealed(work/"bge/plan.json"), sealed(work/"bge/complete.json")
    selected = {k: plan[k] for k in ("signature", "tokens", "count", "max_before", "trunc_unique",
                                      "trunc_positions", "shards")}
    selected.update(max_abs=doc["max_abs"], threads=doc["threads"], workers=doc["workers"])
    selected.update({k: v for k, v in sealed(work/"bge/smoke.json").items()
                     if k in ("query_max_abs", "repeat_max_abs")})
    runs = {}
    for name in ("preflight", "index_check", "smoke_audit/complete", "audit/complete", "features/basic",
                 "features/corpus", "p0", "smoke_fit/complete", "bge/plan", "bge/smoke", "bge/complete",
                 "features/dense", "fit/complete", "evaluation/complete"):
        file = work/(name+".json")
        info = sealed(file)
        runs[name] = dict(start=info["start"], end=info["end"], sha256=sha(file))
    cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")), platform.machine())
    save(out/"provenance.json", dict(preflight=sha(work/"preflight.json"), frozen=sha(work/"freeze.json"),
                                    cpu=cpu, encoder=pf["encoder"], index=pf["index"] | idx, documents=selected,
                                    stages=runs, no_new_retrieval=True, no_reader_or_judge=True))


if __name__ == "__main__":
    work, out = roots(sys.argv[1])
    export(out/"cost.csv", costs(work))
    provenance(work, out)
