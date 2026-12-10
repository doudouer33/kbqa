"""Run the frozen V6 Reader over all eight original-order BM25 prefixes."""

import argparse
import json
import os
import random
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path

from ..adapters import OpenAIReader, ServiceError, chat_token_ids, load_tokenizer, prompt_messages, request_json
from ..data import QUESTION_FIELDS, question_key
from ..evaluate import RETRYABLE_GENERATION, p3_score_observation, validate_gold
from ..g0 import ROOT, sha256
from ..g1_retrieval import KS, read_sample, validate_hits
from ..g1_samples import jsonl
from ..storage import Journal, config_id, export_json, open_run
from .formal_reader import TFDS_CACHE_SHA, TFDS_CONFIG_ID, check_service, input_profile, load_inputs, prediction_key, read_json
from .prompt_compare import REFUSAL, metrics
from .prompt_compare_v6 import V6, V6Tokenizer, audit_v6

READER = "14b"
PROMPT = dict(version="reader-en-v6", system=V6)
PROBE_WORKERS = (1, 2, 4)  # The frozen server admits at most four simultaneous sequences.
MATCH_FIELDS = ("prompt_token_ids", "prediction", "extracted_answer", "finish_reason", "status",
                "acc", "em", "f1", "input_tokens", "output_tokens")
REUSE_SHA = {
    "manifest.json": "a0cb55eae75494f656bba77d92901948307b10768bf3e99e18bae77c0f5c25c3",
    "run.sqlite3": "4f47038254a32b9e8bcb138d52b199ee2b5cc65024e9e10c715e95e634aa7f6d",
    "predictions.jsonl": "63e1ecbdb8ec719acc9bf2ee82d29e124d105445c85a559281b91c9faa4fe7f0",
}
DEPLOYMENT_SHA = {
    "start-14b-nas.command.sh": "fabf4a5c86aeef19edfa3316e5634395bdb23f9e08b51f59570d5a6a27d95222",
    "p2_nas_reader.py": "685b3a3c7ddf4858081ae0b462ebc3a10613cdc0ac327b8c7e42a23685c08c63",
}


def resolve_run(cache, output):
    tfds = cache / "g1-tfds-20230601.en-001"
    old, _, _, _ = load_inputs("g1", tfds, cache / "g0/p3-provisional-001", output.name)
    config = old["config"]
    sample, questions = read_sample(tfds)
    validate_gold(questions)
    retrieval = list(jsonl(tfds / "bm25/retrieval.jsonl"))
    if sha256(tfds / "bm25/retrieval.jsonl") != TFDS_CACHE_SHA:
        raise ValueError("The frozen Top-64 cache has changed")
    items = {}
    for q, row in zip(questions, retrieval, strict=True):
        if (question_key(q) != question_key(row) or row["status"] != "ok" or row["attempt"] != 1
                or row["config_id"] != TFDS_CONFIG_ID):
            raise ValueError(f"Unaccepted original retrieval: {question_key(q)}")
        validate_hits(row["hits"])
        for k in KS:
            hits = row["hits"][:k]
            context = {field: q[field] for field in QUESTION_FIELDS}
            context.update(k=k, order_id=0, order_seed=None, paragraph_ids=[h["id"] for h in hits],
                           original_ranks=[h["rank"] for h in hits])
            items[prediction_key(context, READER)] = (q, hits, context)

    reuse = cache / "reader-prompt-v6-001"
    if any(sha256(reuse / name) != expected for name, expected in REUSE_SHA.items()):
        raise ValueError("Frozen V6 reuse source files have changed")
    historical = read_json(reuse / "manifest.json")
    source = historical["config"]
    if (source["experiment"] != "reader-prompt-comparison-v6"
            or config_id(source) != historical["config_id"]
            or source["prompts"]["v6"] != PROMPT["system"] or source["prompt_versions"]["v6"] != PROMPT["version"]
            or any(source[field] != config[field] for field in (
                "cache", "generation", "scoring_policy", "environment", "p3_config_id"))):
        raise ValueError("The V6 source uses a different experimental configuration")
    settings = config["generation"]["readers"][READER]
    tokenizer = load_tokenizer(settings["tokenizer"]["path"])
    reuse_fields = {key: historical[key] for key in ("run_id", "config_id")}
    with closing(sqlite3.connect((reuse / "run.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        if json.loads(db.execute("SELECT manifest FROM run").fetchone()[0]) != historical:
            raise ValueError("Source manifest does not match the V6 database")
        saved = Journal(db).latest("prediction")
        if (len(saved) != 300 or list(saved.values()) != list(jsonl(reuse / "predictions.jsonl"))
                or any(k[0] != "v6" or row["status"] != "ok" for k, row in saved.items())
                or Counter((k[1], k[-2]) for k in saved) != Counter({
                    (dataset, k): 20 for dataset in sample["sources"] for k in (0, 8, 64)})):
            raise ValueError("Expected the 300 accepted original-order V6 rows")
        reused = {k[1:]: row for k, row in saved.items()}
        audit_v6(Journal(db), reuse_fields, {("v6", *k): ("v6", *items[k]) for k in reused},
                 V6Tokenizer(tokenizer), settings["model"], 256)

    source_files = tuple(config["source_sha256"]) + (
        "tokenes_r/g1_samples.py", "tokenes_r/ops/prompt_compare.py", "tokenes_r/ops/prompt_compare_v6.py",
        "tokenes_r/ops/formal_original.py", "official_evaluation/hotpotqa/hotpot_evaluate_v1.py",
    )
    generation = dict(config["generation"])
    del generation["workers"]
    config.update(experiment="formal-v6-original", data=sample["sources"], prompt=PROMPT,
                  generation=generation, deployment_sha256=DEPLOYMENT_SHA, refusal_pattern=REFUSAL.pattern,
                  reuse=dict(**reuse_fields, sha256=REUSE_SHA, observations=len(reused)),
                  source_sha256={name: sha256(ROOT / name) for name in source_files})
    manifest = dict(old, config_id=config_id(config))
    return manifest, questions, retrieval, items, reused, V6Tokenizer(tokenizer)


def parallel_observe(items, observe, workers):
    """Keep only one outstanding request per worker, with SQLite writes on the caller."""
    todo = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for _ in range(workers):
            task = next(todo, None)
            if task is None:
                break
            key, item = task
            pending[pool.submit(observe, item)] = key
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                yield pending.pop(future), future.result()
                task = next(todo, None)
                if task is not None:
                    key, item = task
                    pending[pool.submit(observe, item)] = key


def compare_probes(items, client, output, fields):
    """Require exact output agreement with same-session serial controls."""
    groups = {}
    for key, item in items.items():
        groups.setdefault((key[0], key[-2]), []).append((key, item))
    rng = random.Random(42)
    selected = [rng.choice(group) for group in groups.values()]
    rng.shuffle(selected)
    baseline = {}
    benchmark = []
    observations = []
    for workers in (1, 1, *PROBE_WORKERS[1:]):
        started = time.monotonic()
        observed = {key: dict(row, observation_source="probe")
                    for key, row in parallel_observe(selected, client, workers)}
        elapsed = time.monotonic() - started
        observations.extend(dict(key=key, probe_round=len(benchmark), workers=workers, **row)
                            for key, row in observed.items())
        mismatch = [list(key) for key, row in observed.items() if baseline and
                    any(row[field] != baseline[key][field] for field in MATCH_FIELDS)]
        failed = [list(key) for key, row in observed.items() if row["acc"] is None]
        if not baseline:
            baseline = observed
        benchmark.append(dict(workers=workers, wall_seconds=elapsed, requests_per_second=len(observed) / elapsed,
                              failed=failed, mismatches=mismatch, **metrics(list(observed.values()))))
        export_json(output / "concurrency_predictions.jsonl", observations, lines=True)
        print(f"Probe workers={workers}: {len(observed)} in {elapsed:.2f}s, "
              f"{len(mismatch)} differing, {len(failed)} failed", flush=True)
        if failed:
            raise ValueError("Concurrency probe has an infrastructure failure")
    compatible = [row for row in benchmark[2:] if not row["mismatches"] and
                  row["wall_seconds"] < min(reference["wall_seconds"] for reference in benchmark[:2])]
    selected_workers = min(compatible, key=lambda row: row["wall_seconds"])["workers"] if (
        compatible and not benchmark[1]["mismatches"]) else 1
    result = dict(**fields, matched_fields=MATCH_FIELDS, seed=42, keys=[key for key, _ in selected],
                  selected_workers=selected_workers, rounds=benchmark)
    export_json(output / "concurrency.json", result)
    return result


def generate(journal, items, client, fields, workers):
    saved = {tuple(json.loads(key)): status for key, status in journal.db.execute(
        "SELECT key, json_extract(record, '$.status') FROM attempts WHERE kind='prediction' "
        "AND (key, attempt) IN (SELECT key, max(attempt) FROM attempts WHERE kind='prediction' GROUP BY key)")}
    pending = [(key, item) for key, item in items.items() if key not in saved or saved[key] in RETRYABLE_GENERATION]
    print(f"{len(pending)} pending (workers={workers})", flush=True)
    failures = 0
    with closing(parallel_observe(pending, client, workers)) as rows:
        for index, (key, row) in enumerate(rows, 1):
            journal.append("prediction", key, dict(**fields, **items[key][2], reader=READER, prompt="v6",
                           observation_source="new", workers=workers, **row))
            saved[key] = row["status"]
            failures = failures + 1 if row["status"] in RETRYABLE_GENERATION else 0
            if index % 100 == 0 or index == len(pending):
                print(f"{index}/{len(pending)} requests recorded", flush=True)
            if failures >= 3 or row["status"] == "input_overflow":
                print(f"Paused after {row['status']}: {key}", flush=True)
                break
    return set(saved) == set(items) and all(status in ("ok", "truncated", "format_error") for status in saved.values())


def run(args):
    output = args.output.resolve()
    manifest, questions, retrieval, items, reused, tokenizer = resolve_run(args.cache.resolve(), output)
    fields = {name: manifest[name] for name in ("run_id", "config_id")}
    generation = manifest["config"]["generation"]
    settings = generation["readers"][READER]
    maximum = generation["decode"]["max_tokens"]
    with open_run(output, manifest, not args.prepare) as (journal, stored):
        if args.prepare:
            profile = input_profile(items.values(), tokenizer, settings["context_limit"], maximum)
            export_json(output / "manifest.json", stored)
            export_json(output / "questions.jsonl", questions, lines=True)
            export_json(output / "retrieval.jsonl", retrieval, lines=True)
            export_json(output / "contexts.jsonl", (item[2] for item in items.values()), lines=True)
            for key, row in reused.items():
                reference = {name: row[name] for name in ("run_id", "config_id", "attempt")}
                journal.append("prediction", key, row | fields | dict(observation_source="historical",
                               origin=reference, workers=1))
            export_json(output / "input_profile.json", profile)
            print(f"Frozen {len(questions)} questions and {len(items)} keys, verified and imported {len(reused)} V6 rows")
            return 0
        if args.report:
            from .formal_original_report import report

            return 0 if report(output, journal, stored, questions, retrieval, items, reused, tokenizer) else 2

        if args.generate and journal.db.execute(
                "SELECT count(DISTINCT key) FROM attempts WHERE kind='prediction' AND "
                "json_extract(record, '$.acc') IS NOT NULL").fetchone() == (len(items),):
            print(f"All {len(items)} keys already complete")
            return 0
        env = settings["api_key_env"]
        api_key = os.environ[env] if env else None
        service = check_service(settings, tokenizer.tokenizer, api_key)
        messages = prompt_messages("Was this sentence used for tokenization?", [])
        ids = chat_token_ids(tokenizer, messages)
        endpoint = settings["url"].rstrip("/").removesuffix("/v1")
        probe = request_json(f"{endpoint}/tokenize", dict(model=settings["model"], messages=messages,
                                                         add_generation_prompt=True), 8, api_key)
        if probe["tokens"] != ids:
            raise ValueError("Service and client V6 chat token IDs differ")
        service["v6_tokenizer_probe"] = probe
        export_json(output / f"service-{time.time_ns()}.json", service)
        reader = OpenAIReader(settings, tokenizer, maximum, generation["timeout_seconds"], api_key)

        def observe(item):
            question, paragraphs, _ = item
            return p3_score_observation(reader.observe(question, paragraphs))

        probe_file = output / "concurrency.json"
        if args.probe and not probe_file.exists():
            compare_probes(items, observe, output, fields)
        probe = read_json(probe_file)
        workers = probe["selected_workers"]
        if any(probe[name] != value for name, value in fields.items()) or workers not in PROBE_WORKERS:
            raise ValueError("Concurrency validation does not match the run")
        if args.probe:
            return 0
        return 0 if generate(journal, items, observe, fields, workers) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "tokenes_r/cache")
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "probe", "generate", "report"):
        action.add_argument(f"--{name}", action="store_true")
    try:
        return run(parser.parse_args())
    except (OSError, ServiceError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
