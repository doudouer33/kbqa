"""Smoke, reproducibility probes and resumable 14B-only judging."""
import argparse
import json
import sqlite3
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path

from tokenes_r.adapters import ServiceError, request_json
from tokenes_r.g0 import sha256
from .judge_inputs import (DATASETS, DECODE, MODEL, SOURCE_ID, SYSTEM, digest, encode, lines,
                           require, save)

ROUNDS = (1, 1, 2, 2, 4, 4, 16, 16, 32, 32)  # Client concurrency, engine admits four sequences.


def workload(out):
    m = json.loads((out / "manifest.json").read_text())
    c = m["config"]
    require(digest(c) == m["config_id"] and c["source_id"] == SOURCE_ID and c["system"] == SYSTEM
            and c["decode"] == DECODE and c["judge"]["model"] == MODEL
            and c["prepare_sha256"] == sha256(Path(__file__).with_name("judge_inputs.py"))
            and all(sha256(out / f) == h for f, h in c["prepared"].items()), "workload changed")
    req = {r["judge_id"]: r for r in lines(out / "requests.jsonl")}
    rows = list(lines(out / "mapping.jsonl"))
    require({r["judge_id"] for r in rows if r["status"] == "ok"} == req.keys()
            and len(req) == json.loads((out / "input_profile.json").read_text())["all"]["unique"]["n"]
            and len(rows) == 44000, "bad mapping")
    return m, req, rows


def parse(raw, item):
    if (raw["model"] != MODEL or raw["usage"]["prompt_tokens"] != item["input_tokens"]
            or not 0 < raw["usage"]["completion_tokens"] <= DECODE["max_tokens"]):
        return "infrastructure", None
    if len(raw["choices"]) == 1:
        choice = raw["choices"][0]
        label = choice["text"].strip()
        if choice["finish_reason"] == "stop" and label in ("TRUE", "FALSE"):
            return "ok", int(label == "TRUE")
    return "invalid_output", None


def call(config, item):
    start = time.time()
    raw = error = None
    try:
        raw = request_json(config["judge"]["url"] + "/completions",
                           dict(model=MODEL, prompt=item["prompt"], **DECODE), config["timeout_seconds"])
        status, value = parse(raw, item)
    except (ServiceError, KeyError, TypeError, AttributeError, ValueError) as exc:
        status, value, error = "infrastructure", None, str(exc)
    return dict(judge_id=item["judge_id"], started=start, seconds=time.time()-start,
                response=raw, status=status, semantic_acc=value, error=error)


def journal(db, config_id):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS attempts (
            phase TEXT NOT NULL, uid TEXT NOT NULL, workers INTEGER NOT NULL,
            status TEXT NOT NULL, data TEXT NOT NULL);
        CREATE UNIQUE INDEX IF NOT EXISTS completed ON attempts(phase,uid) WHERE status='ok';
    """)
    identity = digest([config_id, sha256(Path(__file__))])
    with db:
        db.execute("INSERT OR IGNORE INTO metadata VALUES ('identity',?)", (identity,))
    require(db.execute("SELECT value FROM metadata WHERE name='identity'").fetchone() == (identity,),
            "run or implementation changed")


def batch(db, phase, config, items, workers, deadline):
    pending = iter(items)
    started = time.monotonic()
    results = {}
    errors = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        while True:
            while len(active) < workers and time.time()+config["timeout_seconds"]+5 < deadline:
                item = next(pending, None)
                if item is None:
                    break
                active[pool.submit(call, config, item)] = item
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED)[0]:
                item = active.pop(future)
                row = future.result()
                uid = item["judge_id"]
                with db:
                    db.execute("INSERT INTO attempts VALUES(?,?,?,?,?)",
                               (phase, uid, workers, row["status"], encode(row)))
                if row["status"] == "ok":
                    results[uid] = row["semantic_acc"]
                else:
                    errors[row["status"]] += 1
                    if sum(errors.values()) >= 10:
                        raise SystemExit(2)
                if phase == "main" and (len(results) % 500 == 0 or len(results) == 50):
                    print(len(results), "successes", round(time.monotonic()-started, 2), "s", errors, flush=True)
    elapsed = time.monotonic()-started
    if len(results) + sum(errors.values()) < len(items):
        raise SystemExit(4)
    stats = dict(phase=phase, workers=workers, success=len(results), errors=dict(errors),
                 seconds=elapsed, rps=len(results)/elapsed)
    print(stats, flush=True)
    if errors:
        raise SystemExit(2)
    return results, stats


def samples(req, rows):
    # One unique input per dataset, budget and original binary result per pass.
    buckets = {}
    for r in rows:
        if r["judge_id"]:
            key = r["dataset"], r["k"], r["string_acc"]
            buckets.setdefault(key, set()).add(r["judge_id"])
    used, probe = set(), []
    for _ in range(2):
        for key in sorted(buckets):
            uid = min(buckets[key] - used)
            used.add(uid)
            probe.append(req[uid])
    smoke = [req[min(buckets[d, 0, a] - used)] for d in DATASETS for a in (0, 1)]
    return smoke, probe


def select(stats):
    serial = stats[:2]
    require(not serial[1]["different"], "serial scores unstable")
    eligible = {1: max(r["seconds"] for r in serial)}
    for w in sorted(set(ROUNDS) - {1}):
        trials = [r for r in stats if r["workers"] == w]
        if all(not r["different"] for r in trials):
            slowest = max(r["seconds"] for r in trials)
            if slowest < min(r["seconds"] for r in serial):
                eligible[w] = slowest
    return min(eligible, key=eligible.get)


def diagnose(db, out, config, req, rows, deadline):
    smoke, probe = samples(req, rows)
    tag = str(time.time_ns())
    url = config["judge"]["url"].removesuffix("/v1")
    for item in smoke:
        remote = request_json(url + "/tokenize", dict(model=MODEL, messages=item["messages"],
                                                    add_generation_prompt=True), 10)
        require(remote["tokens"] == item["prompt"], "server tokenizer mismatch")
    scores, test = batch(db, tag+"-smoke", config, smoke, 1, deadline)
    require(set(scores.values()) == {0, 1}, "smoke must exercise both score mappings")
    test["scores"] = scores
    save(out / "smoke.json", test)
    stats = []
    for i, w in enumerate(ROUNDS):
        scores, trial = batch(db, f"{tag}-probe-{i}", config, probe, w, deadline)
        if i == 0:
            baseline = scores
        trial["different"] = [u for u in baseline if scores[u] != baseline[u]]
        print("different", len(trial["different"]), flush=True)
        stats.append(trial)
    workers = select(stats)
    rate = len(probe)*2 / sum(t["seconds"] for t in stats if t["workers"] == workers)
    decision = dict(rounds=stats, workers=workers, rps=rate, expected_seconds=len(req)/rate,
                    sample=[i["judge_id"] for i in probe])
    save(out / "concurrency.json", decision)
    with db:
        db.execute("INSERT INTO metadata VALUES ('decision',?)", (encode(decision),))
    print("chosen", workers, "expected main seconds", decision["expected_seconds"], flush=True)
    return decision


def run(out, deadline):
    m, req, rows = workload(out)
    with closing(sqlite3.connect(out / "judge.sqlite3", timeout=60)) as db:
        journal(db, m["config_id"])
        saved = db.execute("SELECT value FROM metadata WHERE name='decision'").fetchone()
        if saved:
            decision = json.loads(saved[0])
            require(decision == json.loads((out / "concurrency.json").read_text()), "decision changed")
        else:
            decision = diagnose(db, out, m["config"], req, rows, deadline)
        done = {u for u, in db.execute("SELECT uid FROM attempts WHERE phase='main' AND status='ok'")}
        require(done <= req.keys(), "foreign keys")
        todo = [item for uid, item in req.items() if uid not in done]
        print(len(todo), "pending", flush=True)
        if todo:
            batch(db, "main", m["config"], todo, decision["workers"], deadline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-epoch", type=int)
    args = parser.parse_args()
    if args.deadline_epoch is None:
        m, req, rows = workload(args.output)
        print([len(s) for s in samples(req, rows)])
    else:
        run(args.output, args.deadline_epoch)
