"""Validate local inputs and select independent, stratified diagnostic samples."""
import json
from pathlib import Path
from tokenes_r.g0 import sha256
from .judge_inputs import (DATASETS, DECODE, MODEL, SOURCE_ID, SYSTEM, digest, lines,
                           require)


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


def prepare_remote(src, out, verification):
    """Reuse the exact audited inputs. Transfer IDs and a synthetic tokenizer check only."""
    import shutil
    import zlib
    from .judge_inputs import encode, save
    from .judge_run import identity
    m, req, rows = workload(src)
    out.mkdir(mode=0o700)
    for f in (*m["config"]["prepared"], "source_audit.json"):
        shutil.copyfile(src / f, out / f)
    config = m["config"]
    config["judge"]["url"] = "http://127.0.0.1:8003/v1"
    config["execution"] = "A800 loopback under independent NAS GPU guard"
    config["input_manifest"] = sha256(src / "manifest.json")
    config_id = digest(config)
    save(out / "manifest.json", dict(config_id=config_id, config=config))
    smoke, probe = samples(req, rows)
    check = json.loads(verification.read_text())
    require(check["token_ids_match"] and check["tokenize_request"]["model"] == MODEL, "probe")
    job = dict(config_id=config_id, config={k: config[k] for k in ("decode", "timeout_seconds")},
               prompts={u: r["prompt"] for u, r in req.items()},
               smoke=[r["judge_id"] for r in smoke], probe=[r["judge_id"] for r in probe],
               token_check=dict(request=check["tokenize_request"], ids=check["local_token_ids"]))
    job["config"]["judge"] = dict(url=config["judge"]["url"])
    (out / "work.zlib").write_bytes(zlib.compress(encode(job).encode()))
    print(config_id, identity(config_id), sha256(out / "work.zlib"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    for name in ("src", "out", "verification"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare_remote(args.src, args.out, args.verification)
