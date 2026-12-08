"""Run the provisional HotpotQA G0 pipeline."""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from urllib.parse import urlsplit

from .adapters import (
    CORPUS, DECODING, ES_QUERY, PROMPT_VERSION, SYSTEM_PROMPT,
    Elasticsearch, OpenAIReader, ServiceError, load_tokenizer,
)
from .data import K, ORDER_COUNT, QUESTION_FIELDS, make_orders, question_key, sample_train, validate_hits
from .evaluate import (
    P3_SCORING_POLICY, RETRYABLE_GENERATION, SCORING_POLICY,
    mean, p3_score_observation, summarize_reader, validate_gold,
)
from .storage import config_id, export_json, open_run

READERS = ("7b", "14b")
TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "vocab.json", "merges.txt")
ROOT = Path(__file__).resolve().parent.parent


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tokenizer_identity(path):
    if not (path / "tokenizer_config.json").is_file():
        raise ValueError(f"missing tokenizer_config.json in {path}")
    files = [path / name for name in TOKENIZER_FILES if (path / name).is_file()]
    files.extend(sorted((path / "chat_templates").glob("*.jinja")))
    return dict(path=str(path), files={str(file.relative_to(path)): sha256(file) for file in files})


def make_manifest(args, data):
    files = sorted((ROOT / "tokenes_r").glob("*.py"))
    files.append(ROOT / "official_evaluation/hotpotqa/hotpot_evaluate_v1.py")
    environment = {name: version(name) for name in ("ijson", "transformers", "tokenizers", "ujson")}
    environment.update(python=platform.python_version(), sqlite=sqlite3.sqlite_version)
    readers = {}
    for reader in READERS:
        tokenizer = getattr(args, f"tokenizer_{reader}").resolve()
        readers[reader] = dict(
            model=getattr(args, f"model_{reader}"), release=getattr(args, f"release_{reader}"),
            url=getattr(args, f"url_{reader}"), tokenizer=tokenizer_identity(tokenizer),
            context_limit=getattr(args, f"context_limit_{reader}"),
            api_key_env=getattr(args, f"api_key_env_{reader}"),
        )
        if readers[reader]["context_limit"] <= args.max_tokens:
            raise ValueError(f"{reader} context limit must exceed max output tokens")

    config = dict(
        scope="provisional", data=data, retrieval=dict(
            backend="elasticsearch_bm25", corpus=CORPUS, index=args.index, index_uuid=args.index_uuid,
            url=args.es_url, query=ES_QUERY, cached_top_k=K,
        ),
        perturbation=dict(seed=args.order_seed, orders=ORDER_COUNT, k=K,
                          algorithm="sha256-question-key-then-python-random-sample"),
        generation=dict(
            transport="openai-completions-token-ids", readers=readers, workers=args.workers,
            decode=dict(max_tokens=args.max_tokens, **DECODING), timeout_seconds=args.timeout,
        ),
        prompt=dict(version=PROMPT_VERSION, system=SYSTEM_PROMPT),
        scoring_policy=args.scoring_policy, environment=environment,
        source_sha256={str(file.relative_to(ROOT)): sha256(file) for file in files},
    )
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return dict(run_id=args.output.name, config_id=config_id(config), config=config,
                git_commit=git.stdout.strip() if git.returncode == 0 else None)


def retrieve_pending(journal, questions, search, latest, run_fields, *, single_attempt):
    pending = [
        question for question in questions
        if question_key(question) not in latest or (
            not single_attempt and latest[question_key(question)]["status"] != "ok"
        )
    ]
    if not pending:
        return
    search.verify_index()
    for question in pending:
        key = question_key(question)
        fields = dict(zip(QUESTION_FIELDS, key))
        hits = None
        status, error = "ok", None
        start = time.monotonic()
        try:
            hits = search.search(question["question"], K)
        except ServiceError as exc:
            status, error = "retrieval_error", str(exc)
        elapsed = time.monotonic() - start
        if status == "ok":
            try:
                validate_hits(hits, K)
            except (KeyError, TypeError, ValueError) as exc:
                status, error = "invalid_hits", str(exc)
        journal.append("retrieval", key, dict(
            **fields, **run_fields, status=status, error=error, hits=hits, retrieval_seconds=elapsed,
        ))


def build_contexts(questions, retrieval, order_seed):
    contexts = []
    for question in questions:
        key = question_key(question)
        row = retrieval.get(key)
        if row is None or row["status"] != "ok":
            continue
        seed, orders = make_orders(row["hits"], key, order_seed)
        for order_id, paragraphs in enumerate(orders):
            fields = dict(zip(QUESTION_FIELDS, key))
            context = dict(**fields, k=K, order_id=order_id, order_seed=seed,
                           paragraph_ids=[hit["id"] for hit in paragraphs],
                           original_ranks=[hit["rank"] for hit in paragraphs])
            contexts.append((question, paragraphs, context))
    return contexts


def generate_pending(journal, contexts, readers, latest, workers, run_fields, *, p3):
    retryable = RETRYABLE_GENERATION if p3 else {"api_error"}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for reader, client in readers.items():
            pending = []
            consecutive_failures = 0
            for question, paragraphs, context in contexts:
                key = (*question_key(question), reader, K, context["order_id"])
                saved = latest.get(key)
                if saved is None or saved["status"] in retryable:
                    pending.append((key, question, paragraphs, context))
            for batch in batched(pending, workers):
                futures = {
                    pool.submit(client.observe, question, paragraphs): (key, context)
                    for key, question, paragraphs, context in batch
                }
                for future in as_completed(futures):
                    key, context = futures[future]
                    row = future.result()
                    if p3:
                        p3_score_observation(row)
                    journal.append("prediction", key, dict(**run_fields, **context, reader=reader, **row))
                    consecutive_failures = consecutive_failures + 1 if row["status"] in retryable else 0
                if p3 and consecutive_failures >= 3:
                    print(f"{reader}: pausing after consecutive infrastructure failures", file=sys.stderr)
                    break


def export_run(output, journal, questions, manifest):
    config = manifest["config"]
    retrieval = journal.latest("retrieval")
    predictions = journal.latest("prediction")
    retrieval_attempts = journal.history("retrieval")
    attempts = journal.history("prediction")
    contexts = build_contexts(questions, retrieval, config["perturbation"]["seed"])
    run_fields = {name: manifest[name] for name in ("run_id", "config_id")}
    per_question = []
    reader_reports = {}
    for reader in READERS:
        rows, report = summarize_reader(questions, reader, predictions,
                                        [row for row in attempts if row["reader"] == reader])
        per_question.extend(dict(**run_fields, k=K, **row) for row in rows)
        reader_reports[reader] = report
    retrieval_status = Counter(row["status"] for row in retrieval.values())
    retrieval_status["missing"] = len(questions) - len(retrieval)
    summary = dict(
        **run_fields, scope="provisional", gate_status="NOT_EVALUATED",
        scoring_policy=config["scoring_policy"], retrieval=dict(
            expected_questions=len(questions), status_counts=dict(retrieval_status),
            attempts=len(retrieval_attempts),
            mean_seconds=mean([row["retrieval_seconds"] for row in retrieval_attempts]),
        ),
        readers=reader_reports,
    )
    export_json(output / "manifest.json", manifest)
    for name, rows in (
        ("questions", questions), ("retrieval", retrieval.values()),
        ("contexts", (dict(**run_fields, **context) for _, _, context in contexts)),
        ("predictions", predictions.values()), ("per_question", per_question),
    ):
        export_json(output / f"{name}.jsonl", rows, lines=True)
    export_json(output / "summary.json", summary)
    return summary


def run_g0(output, manifest, questions, search, readers, resume=False):
    validate_gold(questions)
    with open_run(output, manifest, resume) as (journal, manifest):
        config = manifest["config"]
        run_fields = {name: manifest[name] for name in ("run_id", "config_id")}
        export_json(output / "manifest.json", manifest)
        export_json(output / "questions.jsonl", questions, lines=True)
        p3 = config["scoring_policy"] == P3_SCORING_POLICY
        try:
            retrieve_pending(journal, questions, search, journal.latest("retrieval"), run_fields, single_attempt=p3)
            retrieval = journal.latest("retrieval")
            if p3 and (len(retrieval) != len(questions) or any(row["status"] != "ok" for row in retrieval.values())):
                raise ServiceError("P3 requires all questions to have one valid top-8 retrieval")
            contexts = build_contexts(questions, retrieval, config["perturbation"]["seed"])
            generate_pending(journal, contexts, readers, journal.latest("prediction"),
                             config["generation"]["workers"], run_fields, p3=p3)
        finally:
            summary = export_run(output, journal, questions, manifest)
    return summary


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def service_url(text):
    url = urlsplit(text)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.password is not None or url.query or url.fragment):
        raise argparse.ArgumentTypeError("expected an HTTP(S) base URL without credentials, query, or fragment")
    return text.rstrip("/")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    sample = actions.add_parser("sample", help="print the seeded train sample manifest without connecting to services")
    run = actions.add_parser("run", help="run or resume a provisional G0 batch")
    for action in (sample, run):
        action.add_argument("--train-file", type=Path, required=True)
        action.add_argument("--sample-size", type=positive_int, default=200)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--scoring-policy", choices=(SCORING_POLICY, P3_SCORING_POLICY), default=SCORING_POLICY)
    run.add_argument("--sample-manifest", type=Path, help="verify the run sample against a frozen sample export")
    run.add_argument("--only-reader", choices=READERS, help="run one Reader under the same two-Reader configuration")
    run.add_argument("--es-url", type=service_url, required=True)
    run.add_argument("--index", default="hotpotqa")
    run.add_argument("--index-uuid", required=True)
    run.add_argument("--order-seed", type=int, default=42)
    run.add_argument("--max-tokens", type=positive_int, default=256)
    run.add_argument("--timeout", type=positive_int, default=90)
    run.add_argument("--workers", type=positive_int, default=1, help="maximum in-flight requests to one Reader")
    for reader in READERS:
        run.add_argument(f"--url-{reader}", type=service_url, required=True)
        run.add_argument(f"--model-{reader}", default=f"Qwen2.5-{reader.upper()}-Instruct")
        run.add_argument(f"--release-{reader}", required=True, help="verified deployment/engine identity")
        run.add_argument(f"--tokenizer-{reader}", type=Path, required=True)
        run.add_argument(f"--context-limit-{reader}", type=positive_int, default=32768)
        run.add_argument(f"--api-key-env-{reader}", help="optional environment variable name for the API key")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        data, questions = sample_train(args.train_file, args.sample_size)
        validate_gold(questions)
        if args.action == "sample":
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return 0

        if args.sample_manifest and data != json.loads(args.sample_manifest.read_text(encoding="utf-8")):
            raise ValueError("sample differs from frozen manifest")
        output = args.output.resolve()
        args.output = output
        manifest = make_manifest(args, data)
        search = Elasticsearch(args.es_url, args.index, args.index_uuid, args.timeout)
        readers = {}
        for reader, config in manifest["config"]["generation"]["readers"].items():
            if args.only_reader is not None and reader != args.only_reader:
                continue
            env = config["api_key_env"]
            api_key = os.environ.get(env) if env else None
            if env and not api_key:
                raise ValueError(f"missing API key environment variable {env}")
            readers[reader] = OpenAIReader(
                config, load_tokenizer(config["tokenizer"]["path"]), args.max_tokens, args.timeout, api_key,
            )
        summary = run_g0(output, manifest, questions, search, readers, args.resume)
    except (OSError, ServiceError, ValueError) as error:
        print(f"G0: {error}", file=sys.stderr)
        return 1

    print(output / "summary.json")
    selected_reports = (summary["readers"][reader] for reader in readers)
    return 0 if all(
        report["complete_questions"] == report["expected_questions"]
        and report["token_check_counts"].get("match", 0) == report["expected_observations"]
        and report["tokens"]["output_tokens"]["denominator"] == report["expected_observations"]
        for report in selected_reports
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
