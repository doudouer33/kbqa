"""Generate formal G0 or G1 observations using the accepted TFDS cache."""

import argparse
import json
import os
import platform
import random
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from ..adapters import (
    DECODING, PROMPT_VERSION, SYSTEM_PROMPT, OpenAIReader, ServiceError,
    chat_token_ids, load_tokenizer, prompt_messages, request_json,
)
from ..data import K, QUESTION_FIELDS, question_key
from ..evaluate import P3_SCORING_POLICY, RETRYABLE_GENERATION, p3_score_observation, validate_gold
from ..g0 import ROOT, build_contexts, sha256, tokenizer_identity
from ..g1_retrieval import KS, read_sample, validate_hits
from ..g1_samples import jsonl
from ..storage import config_id, export_json, open_run

SIZES = {"g0": ("7b", "14b"), "g1": ("14b",)}
TFDS_CONFIG_ID = "6f412a24b8c5ed55f15588cad89fbd067a0a87d1f8231dc84e791a6d5102aa0f"
TFDS_CACHE_SHA = "654a37979e93edf804e7b73ee52ddc2aa03e3f900f00b5ed9e9223e6b86c7185"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs(experiment, tfds, p3, run_id):
    sample, all_questions = read_sample(tfds)
    frozen = read_json(p3 / "manifest.json")
    baseline = frozen["config"]
    if (config_id(baseline) != frozen["config_id"] or frozen["run_id"] != "p3-provisional-001"
            or baseline["scope"] != "provisional"):
        raise ValueError("Expected the completed P3 manifest")
    cache = tfds / "bm25"
    cache_manifest = read_json(cache / "manifest.json")
    cache_config = cache_manifest["config"]
    if (cache_manifest["config_id"] != TFDS_CONFIG_ID or config_id(cache_config) != TFDS_CONFIG_ID
            or cache_config["questions_sha256"] != sample["questions_sha256"]
            or sha256(cache / "retrieval.jsonl") != TFDS_CACHE_SHA):
        raise ValueError("Frozen TFDS cache identity mismatch")
    loaded = list(jsonl(cache / "retrieval.jsonl"))
    if [question_key(row) for row in loaded] != [question_key(q) for q in all_questions]:
        raise ValueError("Frozen cache and question key sequences differ")
    dataset = "hotpotqa" if experiment == "g0" else "frames"
    questions = [q for q in all_questions if q["dataset"] == dataset]
    if experiment == "g0":
        historical = list(jsonl(p3 / "questions.jsonl"))
        fields = (*QUESTION_FIELDS, "question", "answers", "gold_titles")
        if len(historical) != 200 or any(
            any(old[name] != new[name] for name in fields)
            for old, new in zip(historical, questions, strict=True)
        ) or [q["qid"] for q in questions] != baseline["data"]["qids"]:
            raise ValueError("TFDS HotpotQA question records differ from P3")
    else:
        split = read_json(ROOT / "tokenes_r/frames_split_v1.json")
        if {q["qid"] for q in questions} != {str(qid) for qid in split["dev_ids"]}:
            raise ValueError("TFDS FRAMES question IDs differ from the frozen dev split")
    validate_gold(questions)

    retrieval = {question_key(row): row for row in loaded if row["dataset"] == dataset}
    for row in retrieval.values():
        if row["status"] != "ok" or row["attempt"] != 1 or row["config_id"] != TFDS_CONFIG_ID:
            raise ValueError(f"Unaccepted cached retrieval: {question_key(row)}")
        validate_hits(row["hits"])

    generation = dict(baseline["generation"])
    generation["readers"] = {size: generation["readers"][size] for size in SIZES[experiment]}
    prompt = dict(version=PROMPT_VERSION, system=SYSTEM_PROMPT)
    if (baseline["prompt"] != prompt or baseline["scoring_policy"] != P3_SCORING_POLICY
            or generation["decode"] != dict(DECODING, max_tokens=256)
            or generation["workers"] != 1 or generation["timeout_seconds"] != 90):
        raise ValueError("P3 prompt, scoring, or decoding differs from the frozen protocol")
    for size, reader in generation["readers"].items():
        if tokenizer_identity(Path(reader["tokenizer"]["path"])) != reader["tokenizer"]:
            raise ValueError(f"{size} tokenizer differs from P3")
    generation["enable_prefix_caching"] = False
    perturbation = baseline["perturbation"]
    if perturbation["seed"] != 42 or perturbation["k"] != K or perturbation["orders"] != 4:
        raise ValueError("Unexpected P3 order settings")
    if experiment == "g0":
        contexts = build_contexts(questions, retrieval, perturbation["seed"])
    else:
        contexts = []
        for q in questions:
            hits = retrieval[question_key(q)]["hits"]
            for k in KS:
                prefix = hits[:k]
                context = {field: q[field] for field in QUESTION_FIELDS}
                context.update(k=k, order_id=0, order_seed=None, paragraph_ids=[h["id"] for h in prefix],
                               original_ranks=[h["rank"] for h in prefix])
                contexts.append((q, prefix, context))

    module = ROOT / "tokenes_r"
    files = [Path(__file__), *(module / name for name in (
        "adapters.py", "data.py", "evaluate.py", "g0.py", "g1_retrieval.py", "storage.py")),
        ROOT / "official_evaluation/hotpotqa/hotpot_evaluate_v1.py"]
    environment = {name: version(name) for name in ("transformers", "tokenizers", "ujson")}
    environment.update(python=platform.python_version(), sqlite=sqlite3.sqlite_version)
    config = dict(
        scope="formal", experiment=experiment, data=sample["sources"][dataset],
        cache=dict(run_id=cache_manifest["run_id"], config_id=TFDS_CONFIG_ID,
                   retrieval_sha256=TFDS_CACHE_SHA, **cache_config),
        generation=generation, prompt=prompt, scoring_policy=P3_SCORING_POLICY,
        perturbation=perturbation if experiment == "g0" else dict(orders=1, ks=list(KS), algorithm="bm25-original"),
        p3_config_id=frozen["config_id"], environment=environment,
        source_sha256={str(path.resolve().relative_to(ROOT)): sha256(path) for path in files},
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(run_id=run_id, config_id=config_id(config), git_commit=commit, config=config)
    return manifest, questions, retrieval, contexts


def prediction_key(context, reader):
    return (*question_key(context), reader, context["k"], context["order_id"])


def input_profile(contexts, tokenizer, context_limit, max_tokens):
    groups = {}
    for question, paragraphs, context in contexts:
        count = len(chat_token_ids(tokenizer, prompt_messages(question["question"], paragraphs)))
        if count + max_tokens > context_limit:
            raise ValueError(f"Input overflow: {prediction_key(context, '')} has {count} input tokens")
        groups.setdefault(context["k"], []).append(count)
    return {str(k): dict(count=len(values), total=sum(values), mean=sum(values) / len(values),
                         min=min(values), max=max(values)) for k, values in groups.items()}


def check_service(reader, tokenizer, api_key):
    url = reader["url"].rstrip("/")
    metadata = request_json(f"{url}/models", None, 8, api_key)
    matches = [item for item in metadata["data"] if item["id"] == reader["model"]]
    if len(matches) != 1 or matches[0]["max_model_len"] != reader["context_limit"]:
        raise ValueError("Unexpected active model identity or context limit")
    base = url.removesuffix("/v1")
    engine = request_json(f"{base}/version", None, 8, api_key)
    if engine["version"] != "0.6.1.post1":
        raise ValueError(f"Unexpected inference engine version: {engine}")
    from urllib.request import ProxyHandler, build_opener

    with build_opener(ProxyHandler({})).open(f"{base}/metrics", timeout=8) as response:
        metrics = response.read().decode().splitlines()
    cache_config = [line for line in metrics if line.startswith("vllm:cache_config_info{")]
    if len(cache_config) != 1 or 'enable_prefix_caching="False"' not in cache_config[0]:
        raise ValueError("Inference engine must have prefix caching disabled")
    messages = prompt_messages("Was this sentence used for tokenization?", [])
    check = request_json(f"{base}/tokenize", dict(model=reader["model"], messages=messages,
                                                 add_generation_prompt=True), 8, api_key)
    if check["tokens"] != chat_token_ids(tokenizer, messages):
        raise ValueError("Service and client chat token IDs differ")
    return dict(model=matches[0], engine=engine, cache_config=cache_config[0], tokenizer_probe=check)


def generate(journal, contexts, reader, client, run_fields, pilot_questions):
    latest = journal.latest("prediction")
    expected = {prediction_key(context, reader) for _, _, context in contexts}
    eligible = [item for item in contexts if pilot_questions is None or question_key(item[0]) in pilot_questions]
    pending = [item for item in eligible if (
        (saved := latest.get(prediction_key(item[2], reader))) is None
        or saved["status"] in RETRYABLE_GENERATION
    )]
    consecutive_failures = 0
    print(f"{reader}: {len(pending)} pending; starting inference", flush=True)
    for index, (question, paragraphs, context) in enumerate(pending, 1):
        key = prediction_key(context, reader)
        row = p3_score_observation(client.observe(question, paragraphs))
        journal.append("prediction", key, dict(**run_fields, **context, reader=reader, **row))
        consecutive_failures = consecutive_failures + 1 if row["status"] in RETRYABLE_GENERATION else 0
        if index % 50 == 0 or index == len(pending):
            print(f"{reader}: {index}/{len(pending)} requests recorded", flush=True)
        if consecutive_failures >= 3 or row["status"] == "input_overflow":
            print(f"{reader}: paused after inference failure: {row['status']}", file=sys.stderr, flush=True)
            break
    latest = journal.latest("prediction")
    targets = {prediction_key(context, reader) for _, _, context in eligible}
    scored = {key for key in expected if key in latest and latest[key]["acc"] is not None}
    return targets <= scored


def run(args):
    output = args.output.resolve()
    manifest, questions, retrieval, contexts = load_inputs(args.experiment, args.tfds, args.p3, output.name)
    config = manifest["config"]
    settings = config["generation"]
    readers = settings["readers"]
    reader = args.reader
    if reader and reader not in readers:
        raise ValueError(f"{args.experiment} does not use {reader}")
    run_fields = {name: manifest[name] for name in ("run_id", "config_id")}
    with open_run(output, manifest, args.resume) as (journal, manifest):
        if not args.resume:
            export_json(output / "manifest.json", manifest)
            export_json(output / "questions.jsonl", questions, lines=True)
            export_json(output / "retrieval.jsonl", retrieval.values(), lines=True)
            export_json(output / "contexts.jsonl", (dict(**run_fields, **context) for _, _, context in contexts),
                        lines=True)
        profiles_path = output / "input_profile.json"
        profiles = read_json(profiles_path) if profiles_path.exists() else {}
        selected = readers if args.prepare else (reader,)
        complete = True
        for size in selected:
            settings_for_size = readers[size]
            tokenizer = load_tokenizer(settings_for_size["tokenizer"]["path"])
            if size not in profiles:
                profiles[size] = input_profile(contexts, tokenizer, settings_for_size["context_limit"],
                                               settings["decode"]["max_tokens"])
                export_json(profiles_path, profiles)
            if args.prepare:
                continue
            eligible = None
            if args.pilot:
                eligible = set(random.Random(42).sample([question_key(q) for q in questions], args.pilot))
            env = settings_for_size["api_key_env"]
            api_key = os.environ[env] if env else None
            service = check_service(settings_for_size, tokenizer, api_key)
            client = OpenAIReader(settings_for_size, tokenizer, settings["decode"]["max_tokens"],
                                  settings["timeout_seconds"], api_key)
            started_at = time.time()
            try:
                complete = generate(journal, contexts, size, client, run_fields, eligible)
            finally:
                latest = journal.latest("prediction")
                export_json(output / "predictions.jsonl", latest.values(), lines=True)
                export_json(output / f"{size}-stage-{time.time_ns()}.json", dict(
                    service=service, pilot_questions=args.pilot, started_at=started_at,
                    wall_seconds=time.time() - started_at, status_counts=dict(
                        Counter(row["status"] for row in latest.values() if row["reader"] == size))))
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=SIZES)
    for name in ("tfds", "p3", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true", help="freeze inputs and profile length without generation")
    action.add_argument("--reader", choices=SIZES["g0"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", type=int, metavar="QUESTIONS", help="generate a seeded smoke subset of main keys")
    args = parser.parse_args()
    if args.pilot is not None and (args.prepare or not 1 <= args.pilot <= 200):
        parser.error("--pilot requires a Reader and 1–200 questions")
    try:
        return run(args)
    except (OSError, ServiceError, ValueError) as error:
        print(f"{args.experiment}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
