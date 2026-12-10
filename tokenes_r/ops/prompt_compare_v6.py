"""Add V6 to the completed V4/V5 comparison without resampling or retrieving."""

import argparse
import json
import os
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from ..adapters import DECODING, OpenAIReader, chat_token_ids, load_tokenizer, prompt_messages
from ..data import QUESTION_FIELDS, question_key
from ..evaluate import P3_SCORING_POLICY, RETRYABLE_GENERATION, extract_answer, score, validate_gold
from ..g0 import ROOT, sha256, tokenizer_identity
from ..g1_retrieval import validate_hits
from ..g1_samples import jsonl
from ..storage import Journal, config_id, export_json, open_run
from .formal_reader import check_service, input_profile, read_json
from .formal_report import differences, resamples
from .prompt_compare import BUDGETS, PER_DATASET, PROMPTS, REFUSAL, generate, is_refusal, key, metrics, verify_row

V6 = """Answer the question using your own knowledge and any relevant information from the provided passages. Ignore irrelevant information. If the passages are insufficient, use your own knowledge to answer.

Write exactly two lines in this order:
Reasoning: <one brief sentence>
Final answer: <concise answer>

Replace the placeholders. Start each label on its own line and stop after the answer."""
VERSIONS = (*PROMPTS, "v6")
BASELINE_FILES = ("manifest.json", "questions.jsonl", "retrieval.jsonl", "generation_plan.jsonl",
                  "historical_v4.jsonl", "predictions.jsonl", "run.sqlite3")


class V6Tokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def apply_chat_template(self, messages, **options):
        messages[0]["content"] = V6
        return self.tokenizer.apply_chat_template(messages, **options)


def load_baseline(baseline, output):
    previous = read_json(baseline / "manifest.json")
    old = previous["config"]
    files = {name: sha256(baseline / name) for name in BASELINE_FILES}
    settings = old["generation"]["readers"]["14b"]
    source = {name: sha256(ROOT / name) for name in old["source_sha256"]}
    if (baseline == output or previous["run_id"] != baseline.name
            or config_id(old) != previous["config_id"] or old["experiment"] != "reader-prompt-comparison"
            or old["ks"] != list(BUDGETS) or old["per_dataset"] != PER_DATASET
            or old["prompts"] != PROMPTS or old["refusal_pattern"] != REFUSAL.pattern
            or old["scoring_policy"] != P3_SCORING_POLICY
            or old["generation"]["decode"] != dict(DECODING, max_tokens=256)
            or old["generation"]["enable_prefix_caching"] is not False or source != old["source_sha256"]
            or tokenizer_identity(Path(settings["tokenizer"]["path"])) != settings["tokenizer"]):
        raise ValueError("Baseline does not match the frozen V4/V5 protocol")

    questions = list(jsonl(baseline / "questions.jsonl"))
    qkeys = [question_key(q) for q in questions]
    counts = Counter(q["dataset"] for q in questions)
    if (len(set(qkeys)) != 100 or list(map(list, qkeys)) != old["question_keys"]
            or counts != dict.fromkeys(("frames", "hotpotqa", "musique", "nq", "triviaqa"), PER_DATASET)):
        raise ValueError("Baseline sample differs from the frozen 100 questions")
    validate_gold(questions)
    retrieval = {}
    for row in jsonl(baseline / "retrieval.jsonl"):
        qkey = question_key(row)
        if (qkey not in qkeys or qkey in retrieval or row["status"] != "ok" or row["attempt"] != 1
                or row["config_id"] != old["cache"]["config_id"]):
            raise ValueError(f"Unexpected frozen retrieval: {qkey}")
        validate_hits(row["hits"])
        retrieval[qkey] = row["hits"]

    items = {}
    for question in questions:
        for k in BUDGETS:
            hits = retrieval[question_key(question)][:k]
            context = {name: question[name] for name in QUESTION_FIELDS}
            context.update(k=k, order_id=0, order_seed=None, paragraph_ids=[hit["id"] for hit in hits],
                           original_ranks=[hit["rank"] for hit in hits])
            items[key("v6", context)] = ("v6", question, hits, context)
    plans = {}
    for row in jsonl(baseline / "generation_plan.jsonl"):
        obs_key = key(row["prompt"], row)
        context = items[("v6", *obs_key[1:])][3]
        if (row["prompt"] not in PROMPTS or obs_key in plans or row["source"] not in ("historical", "new")
                or row != dict(context, prompt=row["prompt"], source=row["source"])):
            raise ValueError(f"Unexpected frozen plan: {obs_key}")
        plans[obs_key] = row["source"]
    if len(plans) != 600:
        raise ValueError("Expected 600 frozen V4/V5 slots")

    config = old | dict(
        experiment="reader-prompt-comparison-v6",
        baseline=dict(run_id=previous["run_id"], config_id=previous["config_id"], sha256=files),
        prompts=PROMPTS | {"v6": V6}, prompt_versions=old["prompt_versions"] | {"v6": "reader-en-v6"},
        source_sha256=source | {str(Path(__file__).resolve().relative_to(ROOT)): sha256(Path(__file__))},
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(run_id=output.name, config_id=config_id(config), git_commit=commit, config=config)
    return previous, manifest, questions, items, plans


def audit_baseline(path, previous, items, plans, tokenizer, model):
    with closing(sqlite3.connect((path / "run.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        if (db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
                or json.loads(db.execute("SELECT manifest FROM run").fetchone()[0]) != previous):
            raise ValueError("Baseline journal integrity or manifest check failed")
        new = Journal(db).latest("prediction")
    historical = list(jsonl(path / "historical_v4.jsonl"))
    if (list(new.values()) != list(jsonl(path / "predictions.jsonl"))
            or config_id(historical) != previous["config"]["historical_rows_sha256"]):
        raise ValueError("Baseline exports differ from the frozen journal or manifest")
    reused = {key("v4", row): row for row in historical}
    if (len(historical) != 80 or set(reused) != {k for k, source in plans.items() if source == "historical"}
            or set(new) != {k for k, source in plans.items() if source == "new"}):
        raise ValueError("Baseline predictions differ from the frozen slots")
    for obs_key, row in (reused | new).items():
        version = obs_key[0]
        _, question, hits, context = items[("v6", *obs_key[1:])]
        old_run = obs_key in reused
        if row["acc"] is None or (not old_run and (
                row["run_id"] != previous["run_id"] or row["config_id"] != previous["config_id"]
                or row["prompt"] != version or row["observation_source"] != "new")):
            raise ValueError(f"Unaccepted baseline observation: {obs_key}")
        verify_row(row, (version, question, hits, context), tokenizer, model, historical=old_run)
    return reused | new


def audit_v6(journal, fields, items, tokenizer, model, maximum):
    if journal.db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("V6 journal integrity check failed")
    terminal = set()
    attempts = []
    for encoded, raw in journal.db.execute(
            "SELECT key, record FROM attempts WHERE kind = 'prediction' ORDER BY key, attempt"):
        obs_key, row = tuple(json.loads(encoded)), json.loads(raw)
        attempts.append(row)
        if obs_key not in items or obs_key in terminal or obs_key != key(row["prompt"], row):
            raise ValueError(f"Unexpected or repeated terminal V6 key: {obs_key}")
        _, question, hits, context = items[obs_key]
        messages = prompt_messages(question["question"], hits)
        ids = chat_token_ids(tokenizer, messages)
        expected = dict(**fields, **context, reader="14b", observation_source="new",
                        messages=messages, prompt_token_ids=ids, prompt_tokens=len(ids))
        if row["acc"] is not None:
            raw = row["raw_response"]
            choice, = raw["choices"]
            finish = choice["finish_reason"]
            usage = raw["usage"]
            answer = extract_answer(choice["text"]) if finish == "stop" else None
            status = "truncated" if finish == "length" else "format_error" if answer is None else "ok"
            quality = dict(acc=0, em=0, f1=0.0) if answer is None else score(answer, question["answers"])
            if (raw["model"] != model or finish not in ("stop", "length")
                    or usage["prompt_tokens"] != len(ids) or not 0 <= usage["completion_tokens"] <= maximum
                    or (finish == "length" and usage["completion_tokens"] != maximum)
                    or row["cached_input_tokens"] not in (None, 0) or row["request_seconds"] <= 0):
                raise ValueError(f"Unaccepted V6 service response: {obs_key}")
            expected.update(**quality, status=status, extracted_answer=answer, prediction=choice["text"],
                            finish_reason=finish, usage=usage, input_tokens=len(ids), engine_input_tokens=len(ids),
                            output_tokens=usage["completion_tokens"], token_check="match")
            terminal.add(obs_key)
        if any(row[name] != value for name, value in expected.items()):
            raise ValueError(f"V6 input or scoring mismatch: {obs_key}")
    return attempts


def paired_stats(pairs, older, newer):
    complete = [(p[older], p[newer]) for p in pairs if older in p and newer in p]
    if not complete:
        return dict(n=0)
    by_question = defaultdict(list)
    for a, b in complete:
        by_question[question_key(a)].append((a["acc"], b["acc"]))
    old, new = zip(*(tuple(map(mean, zip(*scores))) for scores in by_question.values()))
    common = [(a, b) for a, b in complete if a["status"] == b["status"] == "ok"]
    truncations = [(a, b) for a, b in complete if a["status"] == "truncated" and b["status"] != "truncated"]
    refusals = [(a, b) for a, b in common if is_refusal(a["extracted_answer"]) and not is_refusal(b["extracted_answer"])]
    return dict(
        n=len(complete), questions=len(by_question),
        acc_change=differences(new, old, resamples(len(by_question), 1000)),
        incorrect_to_correct=sum(a["acc"] < b["acc"] for a, b in complete),
        correct_to_incorrect=sum(a["acc"] > b["acc"] for a, b in complete),
        truncation_resolved=len(truncations),
        truncation_introduced=sum(a["status"] != "truncated" and b["status"] == "truncated" for a, b in complete),
        truncation_resolved_correct=sum(b["acc"] for _, b in truncations),
        common_parseable=len(common), refusal_resolved=len(refusals),
        refusal_introduced=sum(not is_refusal(a["extracted_answer"]) and is_refusal(b["extracted_answer"])
                               for a, b in common),
        refusal_resolved_correct=sum(b["acc"] for _, b in refusals),
    )


def report(output, items, reused, latest, attempts):
    pairs = []
    for obs_key, (_, question, _, context) in items.items():
        versions = {v: reused[(v, *obs_key[1:])] for v in PROMPTS}
        if obs_key in latest:
            versions["v6"] = latest[obs_key]
        pairs.append(dict(**context, question=question["question"], answers=question["answers"], versions=versions))

    scopes = defaultdict(list)
    for pair in pairs:
        dataset, k = pair["dataset"], pair["k"]
        for label in ((dataset, k), (dataset, "all"), ("all", k), ("all", "all")):
            scopes[label].append(pair["versions"])
        if k:
            scopes["all", "retrieved"].append(pair["versions"])
    groups = []
    for (dataset, k), slots in scopes.items():
        group = dict(dataset=dataset, k=k, expected_per_prompt=len(slots))
        for version in VERSIONS:
            rows = [p[version] for p in slots if version in p]
            counts = [row["input_tokens"] for row in rows if row["acc"] is not None]
            group[version] = metrics(rows) | dict(input_tokens=sum(counts), mean_input_tokens=mean(counts) if counts else None)
        scored = [{v: r for v, r in p.items() if r["acc"] is not None} for p in slots]
        group["paired"] = {f"{a}_to_{b}": paired_stats(scored, a, b)
                           for a, b in (("v4", "v5"), ("v4", "v6"), ("v5", "v6"))}
        groups.append(group)

    transitions = []
    by_qk = {(question_key(p), p["k"]): p["versions"] for p in pairs}
    for dataset in ("all", *sorted({p["dataset"] for p in pairs})):
        for k in BUDGETS[1:]:
            for version in VERSIONS:
                comparable = []
                for (qkey, budget), rows in by_qk.items():
                    if budget == k and (dataset == "all" or dataset == qkey[0]):
                        closed, retrieved = by_qk[qkey, 0].get(version), rows.get(version)
                        if closed and retrieved and closed["status"] == retrieved["status"] == "ok":
                            comparable.append((is_refusal(closed["extracted_answer"]),
                                               is_refusal(retrieved["extracted_answer"])))
                transitions.append(dict(dataset=dataset, k=k, prompt=version, both_parseable=len(comparable),
                                        closed_answer_to_retrieved_refusal=sum(not a and b for a, b in comparable),
                                        closed_refusal_to_retrieved_answer=sum(a and not b for a, b in comparable)))
    scored_new = sum(row["acc"] is not None for row in latest.values())
    summary = dict(complete=scored_new == len(items), expected=len(items) * len(VERSIONS),
                   reused=len(reused), scored_new=scored_new, new_attempts=len(attempts),
                   attempt_status_counts=dict(Counter(row["status"] for row in attempts)),
                   groups=groups, closed_book_to_retrieval=transitions)
    export_json(output / "summary.json", summary)
    export_json(output / "paired_predictions.jsonl", pairs, lines=True)
    return summary["complete"]


def run(args):
    output = args.output.resolve()
    baseline = args.baseline.resolve()
    previous, manifest, questions, items, plans = load_baseline(baseline, output)
    fields = {name: manifest[name] for name in ("run_id", "config_id")}
    generation = manifest["config"]["generation"]
    settings = generation["readers"]["14b"]
    maximum = generation["decode"]["max_tokens"]
    tokenizer = load_tokenizer(settings["tokenizer"]["path"])
    v6_tokenizer = V6Tokenizer(tokenizer)

    with open_run(output, manifest, not args.prepare) as (journal, stored):
        if args.prepare:
            audit_baseline(baseline, previous, items, plans, tokenizer, settings["model"])
            profile = input_profile([item[1:] for item in items.values()],
                                    v6_tokenizer, settings["context_limit"], maximum)
            export_json(output / "manifest.json", stored)
            export_json(output / "questions.jsonl", questions, lines=True)
            export_json(output / "generation_plan.jsonl", (dict(item[3], prompt="v6") for item in items.values()), lines=True)
            export_json(output / "input_profile.json", profile)
            print(f"Frozen {len(questions)} questions, {len(plans)} reused observations, {len(items)} new V6 slots")
            return 0

        latest = journal.latest("prediction")
        if args.report:
            reused = audit_baseline(baseline, previous, items, plans, tokenizer, settings["model"])
            attempts = audit_v6(journal, fields, items, v6_tokenizer, settings["model"], maximum)
            if list(latest.values()) != list(jsonl(output / "predictions.jsonl")):
                raise ValueError("V6 prediction export differs from the journal")
            return 0 if report(output, items, reused, latest, attempts) else 2

        pilot_questions = {question_key(q) for q in questions[:5]}
        targets = {obs_key for obs_key in items if not args.pilot or obs_key[1:4] in pilot_questions}
        pending = [(obs_key, item) for obs_key, item in items.items() if obs_key in targets
                   and (obs_key not in latest or latest[obs_key]["status"] in RETRYABLE_GENERATION)]
        if pending:
            env = settings["api_key_env"]
            api_key = os.environ[env] if env else None
            service = check_service(settings, tokenizer, api_key)
            export_json(output / f"service-{time.time_ns()}.json", service)
            client = OpenAIReader(settings, v6_tokenizer, maximum, generation["timeout_seconds"], api_key)
            generate(journal, pending, {"v6": client}, fields)
            latest = journal.latest("prediction")
        export_json(output / "predictions.jsonl", latest.values(), lines=True)
        return 0 if all(obs_key in latest and latest[obs_key]["acc"] is not None for obs_key in targets) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    for command in ("prepare", "pilot", "generate", "report"):
        action.add_argument(f"--{command}", action="store_true")
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
