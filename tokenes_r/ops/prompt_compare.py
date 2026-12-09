"""Paired V4/V5 Reader comparison over the frozen five-dataset sample."""

import argparse
import json
import os
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median, quantiles

from ..adapters import OpenAIReader, SYSTEM_PROMPT, chat_token_ids, load_tokenizer, prompt_messages
from ..data import QUESTION_FIELDS, question_key
from ..evaluate import RETRYABLE_GENERATION, extract_answer, p3_score_observation, score, validate_gold
from ..g0 import ROOT, sha256
from ..g1_retrieval import read_sample, validate_hits
from ..g1_samples import jsonl
from ..storage import config_id, export_json, open_run
from .formal_reader import check_service, input_profile, load_inputs, prediction_key, read_json
from .formal_report import differences, resamples

V5 = """Answer the question using your own knowledge and the provided passages, if available. Use relevant information from the passages, and ignore irrelevant information.

Reason through the question as needed before providing your final answer.

Use the following format:

Reasoning: <your reasoning>
Final answer: <concise answer>

Place the final answer on a separate last line. Do not include any text after the final answer."""
PROMPTS = {"v4": SYSTEM_PROMPT, "v5": V5}
BUDGETS = (0, 8, 64)
SEED = 42
PER_DATASET = 20
REFUSAL = re.compile(
    r"(?:i (?:do not|don't) know|unknown|n/a|unanswerable|no answer(?: (?:available|provided|found))?|"
    r"(?:not enough|insufficient) (?:information|context|evidence)(?: to .+)?|"
    r"(?:the answer is )?not (?:available|provided|specified|given|stated|mentioned|found)(?: .+)?|"
    r"(?:i )?(?:cannot|can not|can't|could not|couldn't|unable to) (?:determine|answer|find|provide|be determined)\b.*|"
    r"(?:the answer )?(?:cannot|can not|can't|could not|couldn't) be determined\b.*|"
    r"(?:the )?(?:provided )?(?:passages?|context|information) (?:do not|does not|don't|doesn't) "
    r"(?:contain|provide|include|mention|specify|give|state)\b.*)",
    re.IGNORECASE,
)


class V5Tokenizer:
    """Apply V5 at the chat boundary while retaining the frozen V4 adapter source."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, messages, **options):
        # The adapter stores this same request-local message list in its audit record.
        messages[0]["content"] = V5
        return self.tokenizer.apply_chat_template(messages, **options)


def key(version, context):
    return (version, *prediction_key(context, "14b"))


def is_refusal(answer):
    return answer is not None and REFUSAL.fullmatch(answer.strip().rstrip(".!?").strip()) is not None


def verify_row(row, item, tokenizer, model, *, historical=False):
    version, question, paragraphs, context = item
    messages = prompt_messages(question["question"], paragraphs)
    messages[0]["content"] = PROMPTS[version]
    ids = chat_token_ids(tokenizer, messages)
    # G0 attached the perturbation seed to all slots, including untouched BM25 order.
    compared = {name: value for name, value in context.items() if not historical or name != "order_seed"}
    if (row["messages"] != messages or row["prompt_token_ids"] != ids or row["prompt_tokens"] != len(ids)
            or row["reader"] != "14b" or any(row[name] != value for name, value in compared.items())):
        raise ValueError(f"Input differs for {key(version, context)}")
    if row["acc"] is None:
        return
    response = row["raw_response"]
    choice, = response["choices"]
    usage = response["usage"]
    finish = choice["finish_reason"]
    if (finish not in ("stop", "length") or finish != row["finish_reason"]
            or response["model"] != model or choice["text"] != row["prediction"] or usage != row["usage"]
            or usage["prompt_tokens"] != len(ids) or row["input_tokens"] != len(ids)
            or row["engine_input_tokens"] != len(ids) or row["token_check"] != "match"
            or row["output_tokens"] != usage["completion_tokens"] or row["cached_input_tokens"] not in (None, 0)
            or row["request_seconds"] is None or row["request_seconds"] <= 0):
        raise ValueError(f"Response or usage differs for {key(version, context)}")
    answer = extract_answer(choice["text"]) if finish == "stop" else None
    status = "truncated" if finish == "length" else "format_error" if answer is None else "ok"
    scores = dict(acc=0, em=0, f1=0.0) if answer is None else score(answer, question["answers"])
    if (row["extracted_answer"] != answer or row["status"] != status
            or any(row[name] != value for name, value in scores.items())):
        raise ValueError(f"Frozen scores differ for {key(version, context)}")


def reuse(run, formal, candidates, tokenizer):
    stored = read_json(run / "manifest.json")
    old = stored["config"]
    required = ("cache", "prompt", "scoring_policy")
    if (stored["run_id"] != run.name or config_id(old) != stored["config_id"]
            or any(old[name] != formal[name] for name in required)
            or old["generation"]["enable_prefix_caching"] != formal["generation"]["enable_prefix_caching"]):
        raise ValueError(f"Historical protocol differs: {run}")
    previous = old["generation"].copy()
    previous["readers"] = {"14b": previous["readers"]["14b"]}
    if previous != formal["generation"]:
        raise ValueError(f"Historical 14B deployment or decoding differs: {run}")
    old_questions = {question_key(q): q for q in jsonl(run / "questions.jsonl")}
    db_path = run / "run.sqlite3"
    selected = {}
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Historical journal is corrupt: {run}")
        if json.loads(db.execute("SELECT manifest FROM run").fetchone()[0]) != stored:
            raise ValueError(f"Historical manifest differs from its journal: {run}")
        for item in candidates:
            version, question, _, context = item
            result = db.execute(
                "SELECT attempt, record FROM attempts WHERE kind = 'prediction' AND key = ? "
                "ORDER BY attempt DESC LIMIT 1", (json.dumps(prediction_key(context, "14b"),
                                                               ensure_ascii=False, separators=(",", ":")),)
            ).fetchone()
            if result is None:
                continue
            attempt, record = result
            row = json.loads(record)
            if row["acc"] is None:
                continue
            previous_question = old_questions[question_key(question)]
            if (any(question[field] != previous_question[field] for field in ("question", "answers"))
                    or row["run_id"] != run.name or row["config_id"] != stored["config_id"]):
                raise ValueError(f"Historical question or run identity differs: {key(version, context)}")
            verify_row(row, item, tokenizer, previous["readers"]["14b"]["model"], historical=True)
            selected[key(version, context)] = dict(row, attempt=attempt, observation_source="historical")
    return selected


def prepare(args):
    cache = args.cache
    p3 = cache / "g0/p3-provisional-001"
    tfds = cache / "g1-tfds-20230601.en-001"
    manifest, _, _, _ = load_inputs("g1", tfds, p3, "g1-reader-tfds-001")
    formal = manifest["config"]
    sample, frozen_questions = read_sample(tfds)
    groups = defaultdict(list)
    for question in frozen_questions:
        groups[question["dataset"]].append(question)
    selections = [
        random.Random(SEED).sample(sorted(group, key=question_key), PER_DATASET)
        for _, group in sorted(groups.items())
    ]
    # Round-robin across datasets and alternate the starting Prompt on paired new calls.
    questions = [q for group in zip(*selections, strict=True) for q in group]
    selected_keys = {question_key(q) for q in questions}
    retrieval = {}
    for row in jsonl(tfds / "bm25/retrieval.jsonl"):
        qkey = question_key(row)
        if qkey in selected_keys:
            if row["status"] != "ok" or row["attempt"] != 1 or row["config_id"] != formal["cache"]["config_id"]:
                raise ValueError(f"Unaccepted retrieval: {qkey}")
            validate_hits(row["hits"])
            retrieval[qkey] = row
    validate_gold(questions)
    items = {}
    for index, question in enumerate(questions):
        prefix = retrieval[question_key(question)]["hits"]
        for k in BUDGETS:
            hits = prefix[:k]
            context = {field: question[field] for field in QUESTION_FIELDS}
            context.update(k=k, order_id=0, order_seed=None, paragraph_ids=[hit["id"] for hit in hits],
                           original_ranks=[hit["rank"] for hit in hits])
            for version in (("v4", "v5") if index % 2 == 0 else ("v5", "v4")):
                items[key(version, context)] = (version, question, hits, context)

    settings = formal["generation"]["readers"]["14b"]
    tokenizer = load_tokenizer(settings["tokenizer"]["path"])
    references = {
        "frames": cache / "g1/g1-reader-tfds-001",
        "hotpotqa": cache / "g0/g0-formal-tfds-001",
    }
    historical = {}
    for dataset, run in references.items():
        candidates = [item for item in items.values() if item[0] == "v4" and item[1]["dataset"] == dataset]
        historical.update(reuse(run, formal, candidates, tokenizer))
    config = dict(
        experiment="reader-prompt-comparison", seed=SEED, ks=list(BUDGETS), per_dataset=PER_DATASET,
        question_keys=[list(question_key(q)) for q in questions], sources=sample["sources"],
        historical={run.name: sha256(run / "manifest.json") for run in references.values()},
        historical_rows_sha256=config_id(list(historical.values())),
        prompt_versions={"v4": formal["prompt"]["version"], "v5": "reader-en-v5"},
        prompts=PROMPTS, refusal_pattern=REFUSAL.pattern,
        source_sha256=formal["source_sha256"] | {str(Path(__file__).resolve().relative_to(ROOT)): sha256(Path(__file__))},
        **{field: formal[field] for field in ("cache", "generation", "scoring_policy", "environment", "p3_config_id")},
    )
    manifest.update(run_id=args.output.name, config=config, config_id=config_id(config))
    return manifest, questions, retrieval, items, historical, tokenizer


def generate(journal, pending, clients, fields):
    failures = 0
    print(f"{len(pending)} requests pending", flush=True)
    for index, (obs_key, (version, question, hits, context)) in enumerate(pending, 1):
        row = p3_score_observation(clients[version].observe(question, hits))
        journal.append("prediction", obs_key, dict(
            **fields, **context, reader="14b", prompt=version, observation_source="new", **row))
        failures = failures + 1 if row["status"] in RETRYABLE_GENERATION else 0
        if index % 25 == 0 or index == len(pending):
            print(f"{index}/{len(pending)} requests recorded", flush=True)
        if failures >= 3 or row["status"] == "input_overflow":
            print(f"Paused after {row['status']}: {obs_key}", flush=True)
            break


def metrics(rows):
    scored = [row for row in rows if row["acc"] is not None]
    status = Counter(row["status"] for row in rows)
    n = len(scored)
    latency = [row["request_seconds"] for row in scored]
    refusals = sum(is_refusal(row["extracted_answer"]) for row in scored)
    stop = status["ok"] + status["format_error"]
    return dict(
        scored=n, correct=sum(row["acc"] for row in scored),
        acc=mean(row["acc"] for row in scored) if n else None,
        em=mean(row["em"] for row in scored) if n else None,
        f1=mean(row["f1"] for row in scored) if n else None,
        status_counts=dict(status), historical=sum(row["observation_source"] == "historical" for row in scored),
        refusals=refusals, parseable_answers=status["ok"], refusal_rate=refusals / status["ok"] if status["ok"] else None,
        format_errors=status["format_error"], format_error_rate=status["format_error"] / stop if stop else None,
        truncated=status["truncated"], truncation_rate=status["truncated"] / n if n else None,
        output_tokens=sum(row["output_tokens"] for row in scored),
        mean_output_tokens=mean(row["output_tokens"] for row in scored) if n else None,
        mean_request_seconds=mean(latency) if n else None, p50_request_seconds=median(latency) if n else None,
        p95_request_seconds=quantiles(latency, n=20, method="inclusive")[-1] if n > 1 else None,
    )


def report(output, items, historical, latest, attempts):
    observed = historical | latest
    by_group = defaultdict(dict)
    frames = []
    for obs_key, (version, question, _, context) in items.items():
        row = observed.get(obs_key)
        cell = (question["dataset"], context["k"])
        by_group[cell].setdefault(question_key(question), {})[version] = row
        if cell[0] == "frames" and row is not None and row["acc"] is not None:
            frames.append(dict(
                **context, prompt=version, question=question["question"], answers=question["answers"],
                source_run=row["run_id"], source_config_id=row["config_id"],
                **{name: row[name] for name in ("observation_source", "prediction", "extracted_answer", "acc",
                                               "em", "f1", "status", "finish_reason", "output_tokens", "request_seconds")},
                refusal=is_refusal(row["extracted_answer"]),
            ))
    cells = []
    for (dataset, k), pairs in sorted(by_group.items()):
        paired = [pair for pair in pairs.values()
                  if all(pair[v] is not None and pair[v]["acc"] is not None for v in PROMPTS)]
        cell = dict(dataset=dataset, k=k, expected_per_prompt=len(pairs), paired=len(paired))
        for version in PROMPTS:
            cell[version] = metrics([pair[version] for pair in pairs.values() if pair[version] is not None])
        if paired:
            old, new = ([pair[v]["acc"] for pair in paired] for v in PROMPTS)
            cell["paired_acc_change"] = differences(new, old, resamples(len(paired), 1000))
            cell["incorrect_to_correct"] = sum(a < b for a, b in zip(old, new, strict=True))
            cell["correct_to_incorrect"] = sum(a > b for a, b in zip(old, new, strict=True))
        cells.append(cell)
    export_json(output / "frames_predictions.jsonl", frames, lines=True)
    if len(frames) == 120:
        shuffled = list(enumerate(random.Random(SEED).sample(frames, len(frames)), 1))
        export_json(output / "frames_review_key.jsonl", (
            dict(review_id=f"{i:03d}", **{name: row[name] for name in ("dataset", "split", "qid", "k", "prompt")})
            for i, row in shuffled
        ), lines=True)
        blinded = output / "frames_blinded.jsonl"
        if not blinded.exists():
            export_json(blinded, (
                dict(review_id=f"{i:03d}", question=row["question"], answers=row["answers"],
                     answer=row["extracted_answer"], correct=None)
                for i, row in shuffled
            ), lines=True)
    scored_new = sum(row["acc"] is not None for row in latest.values())
    complete = scored_new + len(historical) == len(items)
    summary = dict(complete=complete, expected=len(items), historical=len(historical), scored_new=scored_new,
                   new_attempts=len(attempts), attempt_status_counts=dict(Counter(row["status"] for row in attempts)),
                   frames_predictions=len(frames), groups=cells)
    export_json(output / "summary.json", summary)
    return complete


def run(args):
    manifest, questions, retrieval, items, historical, tokenizer = prepare(args)
    fields = {name: manifest[name] for name in ("run_id", "config_id")}
    generation = manifest["config"]["generation"]
    settings = generation["readers"]["14b"]
    maximum = generation["decode"]["max_tokens"]
    tokenizers = {"v4": tokenizer, "v5": V5Tokenizer(tokenizer)}
    output = args.output
    with open_run(output, manifest, not args.prepare) as (journal, manifest):
        if args.prepare:
            export_json(output / "manifest.json", manifest)
            export_json(output / "questions.jsonl", questions, lines=True)
            export_json(output / "retrieval.jsonl", retrieval.values(), lines=True)
            export_json(output / "historical_v4.jsonl", historical.values(), lines=True)
            export_json(output / "generation_plan.jsonl", (
                dict(**item[3], prompt=item[0], source="historical" if obs_key in historical else "new")
                for obs_key, item in items.items()
            ), lines=True)
            profiles = {
                version: input_profile(
                    [item[1:] for obs_key, item in items.items() if item[0] == version and obs_key not in historical],
                    tok, settings["context_limit"], maximum,
                ) for version, tok in tokenizers.items()
            }
            export_json(output / "input_profile.json", profiles)
            report(output, items, historical, {}, [])
            print(f"Frozen {len(questions)} questions, {len(historical)} historical and {len(items) - len(historical)} new observations")
            return 0

        latest = journal.latest("prediction")
        if args.report:
            if journal.db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Comparison journal integrity check failed")
            attempts = journal.history("prediction")
            terminal = set()
            for row in attempts:
                obs_key = key(row["prompt"], row)
                if (obs_key in historical or obs_key not in items or obs_key in terminal
                        or any(row[name] != value for name, value in fields.items())):
                    raise ValueError(f"Unexpected or repeated terminal observation: {obs_key}")
                verify_row(row, items[obs_key], tokenizer, settings["model"])
                if row["acc"] is not None:
                    terminal.add(obs_key)
            export_json(output / "predictions.jsonl", latest.values(), lines=True)
            return 0 if report(output, items, historical, latest, attempts) else 2

        pilots = {question_key(q) for q in questions[:len({q["dataset"] for q in questions})]}
        targets = {obs_key for obs_key in items if obs_key not in historical
                   and (not args.pilot or obs_key[1:4] in pilots)}
        pending = [(obs_key, item) for obs_key, item in items.items() if obs_key in targets
                   and (obs_key not in latest or latest[obs_key]["status"] in RETRYABLE_GENERATION)]
        if pending:
            env = settings["api_key_env"]
            api_key = os.environ[env] if env else None
            service = check_service(settings, tokenizer, api_key)
            export_json(output / f"service-{time.time_ns()}.json", service)
            clients = {version: OpenAIReader(settings, tok, maximum, generation["timeout_seconds"], api_key)
                       for version, tok in tokenizers.items()}
            generate(journal, pending, clients, fields)
            latest = journal.latest("prediction")
        export_json(output / "predictions.jsonl", latest.values(), lines=True)
        failures = targets - {obs_key for obs_key, row in latest.items() if row["acc"] is not None}
        return 2 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "tokenes_r/cache")
    parser.add_argument("--output", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    for command in ("prepare", "pilot", "generate", "report"):
        action.add_argument(f"--{command}", action="store_true")
    args = parser.parse_args()
    args.cache = args.cache.resolve()
    args.output = args.output.resolve()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
