"""Cost denominators and clocks for CPU stages and a separately authorized document device."""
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
    fields = dict(retrieval_calls=0, generation_calls=0, judge_calls=0)
    records = []

    def record(stage, n, unit, seconds, *, timing=None, sample_unit=None, peak=None, device="CPU", **more):
        clock = dict(p50_ms=None, p95_ms=None, samples=None)
        if timing is not None:
            clock = {k: timing[k] for k in clock}
        records.append(dict(stage=stage, n=n, unit=unit, seconds=seconds,
                            units_per_s=n/seconds if seconds else None,
                            sample_unit=sample_unit, **clock, peak_process_mib=peak, device=device, **fields, **more))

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
    device = doc.get("device", "CPU")
    if device != "CPU":
        accel = sealed(work/"bge/cuda/smoke.json")
        record("BGE_CUDA_validation", 1, "fixed_batch", accel["batch_s"], precision="FP32",
               peak=accel["peak_mib"], device=device, notes="Second fixed batch of 16, output to host.")
        if "cpu_partial" in doc:
            prior = doc["cpu_partial"]
            starts = sorted((work/"logs").glob("encode-*/[0-9]*.start"))
            ends = [p.with_suffix(".end") for p in starts]
            runtime = None
            if starts and all(p.is_file() for p in ends):
                runtime = duration(min(p.read_text() for p in starts), max(p.read_text() for p in ends))
            record("BGE_CPU_interrupted", prior["docs"], "checkpointed_text", runtime,
                   timing=prior["batches"], sample_unit="batch_up_to_16", peak=prior["peak_mib"],
                   threads=",".join(map(str, prior["threads"])), workers=prior["workers"], precision="FP32",
                   notes="Wall includes setup and partial work until migration. Batch times only for "
                   "completed shards. Separate controls only, overlap with CUDA, excluded from D/S.")
    wall = duration(doc["start"], doc["end"])
    record("BGE_encode_wall", plan["count"], "unique_text", wall, timing=doc["batches"],
           sample_unit="batch_up_to_16", peak=doc["peak_mib"], workers=doc["workers"], device=device,
           gpu_allocated_mib=doc.get("gpu_allocated_mib"), gpu_reserved_mib=doc.get("gpu_reserved_mib"),
           threads=",".join(map(str, doc["threads"])), precision="FP32", positions=basic["positions"],
           unique_passages=basic["unique_ids"], tokens=plan["tokens"], truncated=plan["trunc_unique"],
           cache_hits=basic["hits"], notes="First to last shard, includes gaps and saves between shards. "
           "Per-batch times are model forward and normalization, excluding warmup.")
    record("BGE_worker_sum", plan["count"], "unique_text", doc["batches"]["seconds"],
           precision="FP32", device=device, notes="Sum of forward batch seconds over all workers. Overlaps wall time.")
    if device != "CPU":
        launch = sorted((work/"logs").glob("cuda-*/start"))
        launch = [x for x in launch if (x.parent/"exit").exists() and (x.parent/"exit").read_text().strip() == "0"]
    else:
        launch = sorted((work/"logs").glob("encode-*/[0-9]*.start"))
    launch = [p for p in launch if duration(p.read_text(), doc["end"]) >= 0]
    if launch:
        end = [x.with_suffix(".end") if device == "CPU" else x.parent/"end" for x in launch]
        if all(x.is_file() for x in end):
            first, last = min(x.read_text() for x in launch), max(x.read_text() for x in end)
            record("BGE_total_wall", plan["count"], "unique_text", duration(first, last),
                   precision="FP32", device=device, workers=doc["workers"], threads=",".join(map(str, doc["threads"])),
                   notes="From worker launch to exit, including initialization, model hash, loading, "
                   "warmup and writes. Includes in-process CUDA validation. Excludes tokenization and CPU smoke.")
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
    fit_jobs = [sealed(work/"fit/complete.json")]
    if (work/"early/complete.json").is_file():
        fit_jobs.append(sealed(work/"early/complete.json"))
    wall = sum(duration(m["start"], m["end"]) for m in fit_jobs)
    record("fit_job_wall", 145, "fold_method", wall,
           notes="Sum of active fit stages, 135 LogisticRegression fits plus 10 reference lookups, "
           "including transformations, permutations and artifact writes.")
    evaluated = sealed(work/"evaluation/complete.json")
    record("evaluate_wall", REPS, "bootstrap_replicate", duration(evaluated["start"], evaluated["end"]),
           notes="All metrics, intervals, negative groups and table writes together. No retraining.")
    fields = dict.fromkeys(k for row in records for k in row)
    return [fields | row for row in records]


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
    selected.update(max_abs=doc["max_abs"], threads=doc["threads"], workers=doc["workers"],
                    actual_device=doc.get("device", "CPU"))
    if "device" in doc:
        selected["execution_addendum"] = sealed(work/"bge/cuda/device.json")
        selected["execution_sha256"] = sha(work/"bge/cuda/device.json")
        selected["cuda_validation"] = sealed(work/"bge/cuda/smoke.json")
        if "cpu_partial" in doc:
            selected["cpu_partial"] = {k: v for k, v in doc["cpu_partial"].items() if k != "files"}
    selected.update({k: v for k, v in sealed(work/"bge/smoke.json").items()
                     if k in ("query_max_abs", "repeat_max_abs")})
    runs = {}
    for name in ("preflight", "index_check", "smoke_audit/complete", "audit/complete", "features/basic",
                 "features/corpus", "p0", "smoke_fit/complete", "bge/plan", "bge/smoke", "bge/complete",
                 "features/dense", "fit/complete", "evaluation/complete"):
        file = work/(name+".json")
        info = sealed(file)
        runs[name] = dict(start=info["start"], end=info["end"], sha256=sha(file))
    if (work/"early/complete.json").is_file():
        early = sealed(work/"early/complete.json")
        runs["early/complete"] = dict(start=early["start"], end=early["end"], methods=early["methods"],
                                      sha256=sha(work/"early/complete.json"))
    cpu = next((x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")), platform.machine())
    save(out/"provenance.json", dict(preflight=sha(work/"preflight.json"), frozen=sha(work/"freeze.json"),
                                    cpu=cpu, encoder=pf["encoder"], index=pf["index"] | idx, documents=selected,
                                    stages=runs, no_new_retrieval=True, no_reader_or_judge=True))


if __name__ == "__main__":
    work, out = roots(sys.argv[1])
    export(out/"cost.csv", costs(work))
    provenance(work, out)
