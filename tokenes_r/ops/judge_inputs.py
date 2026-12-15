"""Build the isolated, exact-input V6 Judge workload from accepted Reader exports."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from tokenes_r.adapters import chat_token_ids, load_tokenizer
from tokenes_r.evaluate import extract_answer, score
from tokenes_r.g0 import sha256

SYSTEM = """You are an impartial evaluator of question answering.

Determine whether the predicted answer correctly answers the question based on the reference answer(s).

Evaluation rules:
- Accept semantically equivalent answers, aliases, and paraphrases.
- Accept equivalent numerical values, dates, and units.
- For questions requiring multiple components, all required components must be correct.
- Reject incomplete, contradictory, incorrect, or evasive answers.
- Do not mark an answer correct merely because it contains the reference answer as a substring.
- Do not require identical wording.
- When multiple alternative reference answers are provided, matching any valid alternative is sufficient.

Output exactly one word: TRUE or FALSE."""
DECODE = dict(temperature=0, top_p=1, max_tokens=16, stream=False, n=1, guided_choice=["TRUE", "FALSE"])
DATASETS = ("nq", "triviaqa", "hotpotqa", "musique", "frames")
GRID = {0: 1, 1: 1, 2: 2, 4: 8, 8: 8, 16: 8, 32: 8, 64: 8}
SOURCE_ID = "7278bcd949b9313a4c62dd3031895f601c6650ef321c5071155727d9c29fc776"
KEY = ("dataset", "split", "qid", "k", "order_id", "reader")
MODEL = "Qwen2.5-14B-Instruct"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def messages(q, answer):
    fields = {"Question": q["question"], "Reference answer(s)": q["answers"],
              "Predicted answer": answer}
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": encode(fields)}]


def distribution(values):
    return dict(n=len(values), total=sum(values), mean=sum(values)/len(values),
                **dict(zip(("min", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                           np.percentile(values, [0, 25, 50, 75, 90, 95, 99, 100]).tolist())))


def profile(rows, requests):
    result = {}
    for d in (*DATASETS, "all"):
        subset = [r for r in rows if d == "all" or r["dataset"] == d]
        ids = [r["judge_id"] for r in subset if r["judge_id"]]
        result[d] = dict(observations=len(subset), status=Counter(r["status"] for r in subset),
                         before=distribution([requests[i]["input_tokens"] for i in ids]),
                         unique=distribution([requests[i]["input_tokens"] for i in set(ids)]))
    return result


def observations(src):
    questions = {}
    for q in lines(src / "questions.jsonl"):
        key = tuple(q[f] for f in KEY[:3])
        require(key not in questions and key[1] == ("dev" if key[0] == "frames" else "train"), key)
        questions[key] = q
    require(Counter(k[0] for k in questions) == dict.fromkeys(DATASETS, 200), "question pool")
    pending = {(*key, k, o, "14b") for key in questions for k, n in GRID.items() for o in range(n)}
    for p in lines(src / "predictions.jsonl"):
        key = tuple(p[f] for f in KEY)
        pending.remove(key)
        q = questions[key[:3]]
        choice = p["raw_response"]["choices"][0]
        require(p["config_id"] == SOURCE_ID and p["prompt"] == "v6" and p["token_check"] == "match"
                and p["engine_input_tokens"] == p["input_tokens"] and p["prediction"] == choice["text"]
                and p["finish_reason"] == choice["finish_reason"] in ("stop", "length"), key)
        answer = extract_answer(choice["text"]) if p["finish_reason"] == "stop" else None
        status = "truncated" if p["finish_reason"] == "length" else "ok" if answer else "format_error"
        old = score(answer, q["answers"]) if answer else dict(acc=0, em=0, f1=0.)
        require(p["status"] == status and p["extracted_answer"] == answer
                and all(p[f] == v for f, v in old.items()), key)
        yield dict(zip(KEY, key), status=status, reader_tokens=p["input_tokens"],
                   string_acc=p["acc"], em=p["em"], f1=p["f1"]), messages(q, answer) if answer else None
    require(not pending, f"{len(pending)} missing Reader keys")


def prepare(src, out):
    manifest = json.loads((src / "manifest.json").read_text())
    require(manifest["config_id"] == SOURCE_ID, "wrong source")
    reader = manifest["config"]["generation"]["readers"]["14b"]
    tok = reader["tokenizer"]
    require(reader["model"] == MODEL and all(sha256(Path(tok["path"]) / f) == h
            for f, h in tok["files"].items()), "model/tokenizer mismatch")
    tokenizer = load_tokenizer(tok["path"])
    out.mkdir(mode=0o700)
    requests, rows = {}, []
    with (out / "requests.jsonl").open("x") as work, (out / "mapping.jsonl").open("x") as mapping:
        for row, msgs in observations(src):
            uid = digest(msgs) if msgs else None
            if uid and uid not in requests:
                ids = chat_token_ids(tokenizer, msgs)
                require(len(ids) + DECODE["max_tokens"] <= reader["context_limit"], uid)
                requests[uid] = dict(judge_id=uid, messages=msgs, input_tokens=len(ids), prompt=ids)
                print(encode(requests[uid]), file=work)
            elif uid:
                require(requests[uid]["messages"] == msgs, "digest collision")
            row["judge_id"] = uid
            print(encode(row), file=mapping)
            rows.append(row)
    stats = profile(rows, requests)
    save(out / "input_profile.json", stats)
    config = dict(source_id=SOURCE_ID, source=str(src), source_files={f: sha256(src / f) for f in
                  ("manifest.json", "predictions.jsonl", "questions.jsonl", "summary.json")},
                  judge=reader, system=SYSTEM, decode=DECODE, timeout_seconds=30,
                  deployment_sha256=manifest["config"]["deployment_sha256"], vllm="0.6.1.post1",
                  transport="completions-token-ids", prefix_cache=False,
                  policy="strict uppercase after strip, stop only; Reader format_error/truncated = 0",
                  git_base=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  python=platform.python_version(), packages={p: importlib.metadata.version(p) for p in
                  ("transformers", "tokenizers", "ujson", "numpy")}, prepare_sha256=sha256(Path(__file__)),
                  prepared={f: sha256(out / f) for f in ("mapping.jsonl", "requests.jsonl", "input_profile.json")})
    save(out / "manifest.json", dict(config_id=digest(config), config=config))
    for d, v in stats.items():
        print(d, v["status"], v["before"]["n"], v["unique"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
