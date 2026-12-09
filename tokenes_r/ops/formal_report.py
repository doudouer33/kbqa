"""Audit formal generations and report G0 or G1 statistics from the journal."""

import argparse
import csv
import json
import random
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import combinations
from pathlib import Path
from statistics import mean, median, quantiles

from ..adapters import chat_token_ids, load_tokenizer, prompt_messages
from ..data import K, ORDER_COUNT, question_key
from ..evaluate import extract_answer, request_cost, score, summarize_reader
from ..g1_retrieval import KS
from ..g1_samples import jsonl
from ..storage import Journal, export_json
from .audit_p3 import bootstrap_intervals
from .formal_reader import SIZES, load_inputs, prediction_key, read_json

METRICS = ("acc", "em", "f1")
CALIBRATION_SEED = 42
CALIBRATION_COUNT = 100


def audit_run(run, experiment, tfds, p3):
    manifest, questions, retrieval, contexts = load_inputs(experiment, tfds, p3, run.name)
    stored = read_json(run / "manifest.json")
    if stored["config_id"] != manifest["config_id"]:
        raise ValueError("Generation source or configuration has changed")
    with closing(sqlite3.connect(f"{(run / 'run.sqlite3').as_uri()}?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("Journal integrity check failed")
        if json.loads(db.execute("SELECT manifest FROM run").fetchone()[0]) != stored:
            raise ValueError("Journal and exported manifests differ")
        journal = Journal(db)
        latest = journal.latest("prediction")
        attempts = journal.history("prediction")
    fields = {name: stored[name] for name in ("run_id", "config_id")}
    expected = {
        prediction_key(context, reader): (question, paragraphs, context)
        for reader in SIZES[experiment] for question, paragraphs, context in contexts
    }
    for path, reference in (
        ("questions.jsonl", questions),
        ("retrieval.jsonl", list(retrieval.values())),
        ("contexts.jsonl", [dict(**fields, **context) for _, _, context in contexts]),
        ("predictions.jsonl", list(latest.values())),
    ):
        file = run / path
        actual = list(jsonl(file)) if file.exists() else []
        if actual != reference:
            raise ValueError(f"Audit export differs from inputs or journal: {path}")

    tokenizers = {}
    terminal_keys = set()
    for row in attempts:
        reader = row["reader"]
        key = prediction_key(row, reader)
        if key not in expected or key in terminal_keys:
            raise ValueError(f"Unexpected or repeated terminal observation: {key}")
        question, paragraphs, context = expected[key]
        if any(row[name] != value for name, value in (context | fields).items()):
            raise ValueError(f"Input context metadata differs: {key}")
        tokenizer = tokenizers.get(reader)
        settings = stored["config"]["generation"]["readers"][reader]
        if tokenizer is None:
            tokenizer = tokenizers[reader] = load_tokenizer(settings["tokenizer"]["path"])
        messages = prompt_messages(question["question"], paragraphs)
        ids = chat_token_ids(tokenizer, messages)
        if (row["messages"] != messages or row["prompt_token_ids"] != ids or row["prompt_tokens"] != len(ids)):
            raise ValueError(f"Prompt or prompt token IDs differ: {key}")
        if row["acc"] is None:
            continue
        terminal_keys.add(key)
        response = row["raw_response"]
        choice, = response["choices"]
        usage = response["usage"]
        if (
            response["model"] != settings["model"] or row["usage"] != usage
            or row["input_tokens"] != len(ids) or row["engine_input_tokens"] != len(ids)
            or usage["prompt_tokens"] != len(ids) or row["output_tokens"] != usage["completion_tokens"]
            or row["token_check"] != "match" or row["prediction"] != choice["text"]
            or row["finish_reason"] != choice["finish_reason"]
            or row["cached_input_tokens"] not in (None, 0)
        ):
            raise ValueError(f"Service response or token usage differs: {key}")
        finish = choice["finish_reason"]
        if finish not in ("stop", "length"):
            raise ValueError(f"Scored abnormal finish: {key}")
        answer = extract_answer(choice["text"]) if finish == "stop" else None
        status = "truncated" if finish == "length" else "format_error" if answer is None else "ok"
        scores = dict(acc=0, em=0, f1=0.0) if answer is None else score(answer, question["answers"])
        if row["extracted_answer"] != answer or row["status"] != status or any(
            row[name] != value for name, value in scores.items()
        ):
            raise ValueError(f"Stored status, extraction or scoring differs: {key}")
    return fields, questions, latest, attempts


def resamples(count, repeats):
    rng = random.Random(42)
    return [rng.choices(range(count), k=count) for _ in range(repeats)]


def interval(values, draws):
    dist = [sum(values[i] for i in draw) / len(draw) for draw in draws]
    cuts = quantiles(dist, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def differences(current, baseline, draws):
    values = [new - old for new, old in zip(current, baseline, strict=True)]
    return dict(delta=mean(values), ci95=interval(values, draws))


def detailed_cost(rows, attempts):
    latency = [row["request_seconds"] for row in rows if row["request_seconds"] is not None]
    inputs = [row["engine_input_tokens"] for row in attempts if row["engine_input_tokens"] is not None]
    return dict(
        **request_cost(attempts), attempt_engine_input_tokens=sum(inputs), attempts_with_input_usage=len(inputs),
        attempt_submitted_input_tokens=sum(row["prompt_tokens"] for row in attempts
                                           if row["request_started_at"] is not None),
        final_request_seconds=dict(mean=mean(latency), p50=median(latency),
                                   p95=quantiles(latency, n=20, method="inclusive")[-1]) if len(latency) >= 2 else None,
    )


def study_g0(questions, latest, attempts, p3):
    old = {prediction_key(row, row["reader"]): row for row in jsonl(p3 / "predictions.jsonl")}
    old_stats = read_json(p3 / "summary.json")["readers"]
    draws = resamples(len(questions), 2000)
    reports = {}
    per_question = []
    for reader in SIZES["g0"]:
        reader_attempts = [row for row in attempts if row["reader"] == reader]
        flips, report = summarize_reader(questions, reader, latest, reader_attempts)
        per_question.extend(flips)
        complete = report["complete_questions"] == len(questions)
        reports[reader] = report
        report.update(detailed_cost([r for r in latest.values() if r["reader"] == reader], reader_attempts))
        report["provisional"] = {name: old_stats[reader][name] for name in ("quality", "flip_rate",
                                     "flip_wilson_95", "flip_count", "tokens", "active_request_seconds",
                                     "requests_per_active_second", "output_tokens_per_active_second")}
        if not complete:
            continue
        keys = [[(*question_key(q), reader, K, order) for order in range(ORDER_COUNT)] for q in questions]
        current_rows = [[latest[key] for key in group] for group in keys]
        old_rows = [[old[key] for key in group] for group in keys]
        report["quality_ci95"] = bootstrap_intervals(current_rows)
        report["paired_delta_vs_provisional"] = {
            name: {
                metric: differences(
                    [mean(row[metric] for row in group[orders]) for group in current_rows],
                    [mean(row[metric] for row in group[orders]) for group in old_rows],
                    draws,
                ) for metric in METRICS
            } for name, orders in (("all", slice(None)), ("original", slice(1)), ("perturbed", slice(1, None)))
        }
        report["paired_flip_delta_vs_provisional"] = differences(
            [row["flip"] for row in flips],
            [int(len({row["acc"] for row in group}) == 2) for group in old_rows], draws,
        )
    gate = "INCONCLUSIVE"
    if all(report["complete_questions"] == 200 for report in reports.values()):
        gate = "PASS" if reports["14b"]["flip_count"] >= 20 else "FAIL"
    return dict(readers=reports, gate_status=gate,
                inference=dict(bootstrap_seed=42, bootstrap_replicates=2000, flip_ci="Wilson 95%")), per_question


def flat_curve_test(rows):
    def statistic(counts):
        return sum(count * count for count in counts)

    totals = [sum(row) for row in rows]
    observed = statistic([sum(column) for column in zip(*rows, strict=True)])
    rng = random.Random(42)
    repeats = 10_000
    extreme = 0
    for _ in range(repeats):
        counts = [0] * len(KS)
        for total in totals:
            for index in rng.sample(range(len(KS)), total):
                counts[index] += 1
        extreme += statistic(counts) >= observed
    return dict(pvalue=(extreme + 1) / (repeats + 1), permutations=repeats, seed=42)


def study_g1(questions, latest, attempts):
    reports = {}
    rows = {k: [latest.get((*question_key(q), "14b", k, 0)) for q in questions] for k in KS}
    all_complete = all(row is not None and row["acc"] is not None for group in rows.values() for row in group)
    draws = resamples(len(questions), 1000)
    for k, group in rows.items():
        observed = [row for row in group if row is not None]
        scored = [row for row in observed if row["acc"] is not None]
        cost = detailed_cost(observed, [row for row in attempts if row["k"] == k])
        report = dict(k=k, n=len(scored), expected=len(group), correct=sum(row["acc"] for row in scored),
                      status_counts=dict(Counter(row["status"] for row in observed)),
                      missing=len(group) - len(observed), **cost)
        for metric in (*METRICS, "input_tokens", "output_tokens"):
            values = [row[metric] for row in scored]
            report[metric] = mean(values) if values else None
            report[f"{metric}_ci95"] = interval(values, draws) if len(values) == len(group) else None
        report["input_tokens_total"] = sum(row["input_tokens"] for row in scored)
        report["output_tokens_total"] = sum(row["output_tokens"] for row in scored)
        reports[k] = report
    summary = dict(budgets=list(reports.values()), complete=all_complete,
                   matched_questions=sum(all(rows[k][i] is not None and rows[k][i]["acc"] is not None
                                             for k in KS) for i in range(len(questions))),
                   inference=dict(bootstrap_seed=42, bootstrap_replicates=1000))
    if all_complete:
        summary["paired_differences"] = [
            dict(k_from=lower, k_to=upper, n=len(questions), **{
                metric: differences([r[metric] for r in rows[upper]], [r[metric] for r in rows[lower]], draws)
                for metric in (*METRICS, "input_tokens")
            }) for lower, upper in combinations(KS, 2)
        ]
        summary["flat_acc_permutation_test"] = flat_curve_test(
            [[rows[k][i]["acc"] for k in KS] for i in range(len(questions))])
    return summary


def calibration_sample(questions, latest):
    rng = random.Random(CALIBRATION_SEED)
    budgets = list(KS)
    rng.shuffle(budgets)
    used = set()
    type_counts = Counter()
    selected = []
    first_outcome = dict(zip(budgets, [0, 1] * 4))
    allocations = dict.fromkeys(budgets, 0)
    for index in range(CALIBRATION_COUNT):
        k = budgets[index % len(budgets)]
        target = (first_outcome[k] + allocations[k]) % 2
        pool = [(q, latest[(*question_key(q), "14b", k, 0)]) for q in questions if question_key(q) not in used]
        candidates = [item for item in pool if item[1]["acc"] == target] or pool
        rng.shuffle(candidates)
        question, row = max(candidates, key=lambda item: sum(
            1 / (1 + type_counts[label]) for label in item[0]["reasoning_types"]))
        used.add(question_key(question))
        allocations[k] += 1
        type_counts.update(question["reasoning_types"])
        selected.append((question, row))
    rng.shuffle(selected)
    return selected


def save_calibration(run, fields, questions, latest):
    destination = run / "calibration"
    destination.mkdir(exist_ok=True)
    selected = calibration_sample(questions, latest)
    private = []
    blind = []
    for i, (q, row) in enumerate(selected, 1):
        sample_id = f"FR-{i:03d}"
        private.append(dict(id=sample_id, qid=q["qid"], k=row["k"], order_id=0, reader="14b",
                            reasoning_types=q["reasoning_types"], auto_acc=row["acc"], status=row["status"]))
        blind.append(dict(id=sample_id, question=q["question"], standard_answers=q["answers"],
                          extracted_answer=row["extracted_answer"]))
    manifest = dict(**fields, status="pending_human_scoring", seed=CALIBRATION_SEED,
                    algorithm="shuffled-budget-round-robin, alternating-auto-acc, underrepresented-type priority",
                    distinct_questions=len({row["qid"] for row in private}), sample=private)
    identity = destination / "sample-private.json"
    if identity.exists() and read_json(identity) != manifest:
        raise ValueError("Frozen calibration sample differs")
    if not identity.exists():
        export_json(identity, manifest)
    export_json(destination / "blinded.jsonl", blind, lines=True)
    for reviewer in ("annotator-1", "annotator-2", "adjudicator"):
        sheet = destination / f"{reviewer}.jsonl"
        if not sheet.exists():
            export_json(sheet, (dict(id=row["id"], correct=None, notes=None) for row in blind), lines=True)
    return dict(status=manifest["status"], count=len(blind), seed=CALIBRATION_SEED,
                by_budget=dict(Counter(row["k"] for row in private)),
                by_auto_acc=dict(Counter(row["auto_acc"] for row in private)),
                by_reasoning_type=dict(Counter(t for row in private for t in row["reasoning_types"])))


def save_curve(run, reports):
    columns = ["k", "n", "correct", "acc", "em", "f1", "input_tokens", "input_tokens_total",
               "output_tokens", "output_tokens_total"]
    with (run / "quality_cost.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("g0", "g1"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--tfds", type=Path)
    parser.add_argument("--p3", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.tfds is None or args.p3 is None:
        parser.error("reports require --tfds and --p3")
    fields, questions, latest, attempts = audit_run(run, args.experiment, args.tfds, args.p3)
    if args.experiment == "g0":
        summary, rows = study_g0(questions, latest, attempts, args.p3)
        export_json(run / "per_question.jsonl", (dict(**fields, k=K, **row) for row in rows), lines=True)
    else:
        summary = study_g1(questions, latest, attempts)
        if summary["complete"]:
            summary["calibration"] = save_calibration(run, fields, questions, latest)
        else:
            summary["calibration"] = dict(status="pending_complete_generations", count=0)
        save_curve(run, summary["budgets"])
    export_json(run / "summary.json", dict(**fields, experiment=args.experiment,
                                           audit_status="verified", journal_attempts=len(attempts), **summary))
    print(run / "summary.json")


if __name__ == "__main__":
    main()
