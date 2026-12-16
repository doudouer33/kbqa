"""Audit exact Reader joins, diagnostic decisions and successful main completions."""
import argparse
import csv
import math
import zlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from tokenes_r.adapters import chat_token_ids, load_tokenizer
from tokenes_r.g0 import sha256
from .judge_inputs import KEY, digest, encode, observations, require, save
from .judge_run import ROUNDS, identity, parse, select
from .judge_pack import samples, workload


def audit_source(m, req, rows):
    config = m["config"]
    src = Path(config["source"])
    require(all(sha256(src / f) == h for f, h in config["source_files"].items()), "source changed")
    tokenizer = load_tokenizer(config["judge"]["tokenizer"]["path"])
    for uid, item in req.items():
        ids = chat_token_ids(tokenizer, item["messages"])
        require(uid == digest(item["messages"]) and ids == item["prompt"]
                and len(ids) == item["input_tokens"], uid)
    for row, (expected, messages) in zip(rows, observations(src), strict=True):
        uid = digest(messages) if messages else None
        require(row == dict(expected, judge_id=uid) and (not uid or req[uid]["messages"] == messages),
                tuple(row[k] for k in KEY))
    return dict(config_id=m["config_id"], requests=len(req), mapped=len(rows),
                source_verified=True, token_ids_verified=True)


def attempts(out, m, req, rows):
    phases = defaultdict(dict)
    errors, counts = [], Counter()
    with closing(sqlite3.connect(f"file:{out}/judge.sqlite3?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "sqlite")
        meta = dict(db.execute("SELECT name,value FROM metadata"))
        require(meta["identity"] == identity(m["config_id"]),
                "journal mismatch")
        decision = json.loads(meta["decision"])
        require(decision == json.loads((out / "concurrency.json").read_text()), "decision")
        for phase, uid, w, status, data in db.execute("SELECT * FROM attempts ORDER BY rowid"):
            r = json.loads(data)
            counts[phase, status] += 1
            require(uid in req and r["judge_id"] == uid and r["status"] == status, uid)
            if status != "ok":
                require(r["semantic_acc"] is None, uid)
                errors.append(dict(phase=phase, workers=w, **r))
                continue
            require(uid not in phases[phase] and parse(r["response"], req[uid]) ==
                    ("ok", r["semantic_acc"]), uid)
            phases[phase][uid] = dict(workers=w, **r)

    smoke, probe = samples(req, rows)
    test = json.loads((out / "smoke.json").read_text())
    smoke_scores = {u: r["semantic_acc"] for u, r in phases[test["phase"]].items()}
    require(smoke_scores == test["scores"] and set(smoke_scores.values()) == {0, 1}
            and set(smoke_scores) == {r["judge_id"] for r in smoke}, "smoke")
    ids = [r["judge_id"] for r in probe]
    require(ids == decision["sample"], "diagnostic sample")
    for i, (trial, w) in enumerate(zip(decision["rounds"], ROUNDS, strict=True)):
        records = phases[trial["phase"]]
        require(set(records) == set(ids) and all(r["workers"] == w == trial["workers"] for r in records.values()),
                trial["phase"])
        scores = {u: r["semantic_acc"] for u, r in records.items()}
        if i == 0:
            baseline = scores
        require(set(trial["different"]) == {u for u in ids if baseline[u] != scores[u]}, "probe changes")
    main = phases["main"]
    require(main.keys() == req.keys() and select(decision["rounds"]) == decision["workers"]
            and all(r["workers"] == decision["workers"] for r in main.values()), "incomplete main")
    different = [u for u in ids if baseline[u] != main[u]["semantic_acc"]]
    elapsed = max(r["started"]+r["seconds"] for r in main.values())-min(r["started"] for r in main.values())
    summary = dict(attempts=[dict(phase=p, status=s, n=n) for (p, s), n in counts.items()],
                   abnormal_attempts=len(errors), unique_success=len(main), main_vs_serial=different,
                   main_prompt_tokens=sum(r["response"]["usage"]["prompt_tokens"] for r in main.values()),
                   main_completion_tokens=sum(r["response"]["usage"]["completion_tokens"] for r in main.values()),
                   main_seconds=elapsed, main_rps=len(main)/elapsed,
                   config_id=m["config_id"], workers=decision["workers"])
    return main, errors, summary


def verify_remote(out, m, req, rows):
    job = json.loads(zlib.decompress((out / "work.zlib").read_bytes()))
    require(job["config_id"] == m["config_id"] and job["config"]["decode"] == m["config"]["decode"]
            and job["config"]["judge"]["url"] == m["config"]["judge"]["url"]
            and job["prompts"] == {u: r["prompt"] for u, r in req.items()}, "remote input mismatch")
    for name, items in zip(("smoke", "probe"), samples(req, rows), strict=True):
        require(job[name] == [r["judge_id"] for r in items], name)
    services = list(out.glob("service-*.json"))
    require(services, "no service verification")
    for path in services:
        service = json.loads(path.read_text())
        require(service["match"] and service["tokens"] == job["token_check"]["ids"]
                and service["version"]["version"] == m["config"]["vllm"]
                and service["models"]["data"][0]["id"] == m["config"]["judge"]["model"]
                and 'enable_prefix_caching="False"' in service["cache"][0], path)
    prior = json.loads((out / "prior_diagnostics.json").read_text())
    for record in prior.values():
        require(set(record["invalid_uids"]) <= req.keys(), "missing retry")
    return {k: dict(attempts=v["attempts"], distinct_rejudged=len(v["invalid_uids"]))
            for k, v in prior.items()}


def verify_baseline(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["order_id"] == 0:
            groups[row["dataset"], row["k"]].append(row)
    require(len(groups) == 40, "missing original cells")
    with Path(__file__).parents[1].joinpath("results/v6_original/V6_ORIGINAL_QUALITY_COST.csv").open() as f:
        for r in csv.DictReader(f):
            if r["dataset"] not in {"nq", "triviaqa", "musique", "hotpotqa", "frames"}:
                continue
            group = groups.pop((r["dataset"], int(r["k"])))
            require(len(group) == 200, "BM25 denominator")
            for field, old in (("string_acc", "acc"), ("em", "em"), ("f1", "f1"),
                               ("reader_tokens", "mean_input_tokens")):
                require(math.isclose(float(r[old]), sum(v[field] for v in group)/200, abs_tol=1e-12),
                        (r["dataset"], r["k"], field))
    require(not groups, "unmatched BM25 cells")


def export(out):
    m, req, rows = workload(out)
    main, errors, summary = attempts(out, m, req, rows)
    verify_baseline(rows)
    summary["baseline_cells_verified"] = 40
    if m["config"].get("execution"):
        summary["prior_diagnostics"] = verify_remote(out, m, req, rows)
    for row in rows:
        uid = row["judge_id"]
        if row["status"] == "ok":
            row.update(semantic_acc=main[uid]["semantic_acc"], score_source="judge")
        else:
            require(uid is None and row["status"] in ("format_error", "truncated"), row)
            row.update(semantic_acc=0, score_source="reader_protocol")
    subset = [r for r in rows if r["dataset"] == "hotpotqa" and r["k"] == 8 and r["order_id"] < 4]
    summary["g0"] = []
    for key in ("string_acc", "semantic_acc"):
        by_question = defaultdict(set)
        for r in subset:
            by_question[r["qid"]].add(r[key])
        summary["g0"].append(dict(metric=key, flips=sum(len(v) == 2 for v in by_question.values()),
                                  original=sum(r[key] for r in subset if not r["order_id"]),
                                  perturbed=sum(r[key] for r in subset if r["order_id"])))
    require(summary["g0"][0] == dict(metric="string_acc", flips=21, original=104, perturbed=310),
            "G0 source points changed")
    summary["observations"] = len(rows)
    summary["sources"] = Counter(r["score_source"] for r in rows)
    summary["reader_status"] = Counter(r["status"] for r in rows)
    outputs = {"judge_scores": (main[u] for u in req), "errors": errors, "observations": rows}
    for name, items in outputs.items():
        with (out / (name + ".jsonl")).open("w") as f:
            for r in items:
                print(encode(r), file=f)
    summary["sha256"] = {f: sha256(out / f) for f in ("judge_scores.jsonl", "observations.jsonl",
                         "errors.jsonl", "judge.sqlite3", "concurrency.json", "smoke.json")}
    save(out / "audit.json", summary)
    return summary, req, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit_source(*workload(args.output))
    save(args.output / "source_audit.json", result)
    print(result)
