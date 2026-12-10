"""Recheck G0 with V6 and generate the gated G2 perturbation bank serially."""

import argparse
import hashlib
import json
import os
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from ..adapters import OpenAIReader, ServiceError, chat_token_ids, prompt_messages, request_json
from ..data import K, QUESTION_FIELDS, make_orders, question_key
from ..evaluate import RETRYABLE_GENERATION, p3_score_observation, summarize_reader
from ..g0 import ROOT, sha256
from ..g1_retrieval import KS
from ..storage import canonical_json, config_id, export_json, open_run
from .audit_p3 import bootstrap_intervals
from .formal_original import READER, resolve_run
from .formal_original_report import audit_prediction
from .formal_reader import check_service, load_inputs, prediction_key, read_json
from .formal_report import detailed_cost

BASELINE = "formal-v6-original-002"
READER_CONFIG = "3936208dab8d785b4618e4e1bb9cc1430883a9332131bb115e2bcf1d2d624d83"
BASELINE_SHA = {
    "manifest.json": "2f07e9cb0d4b3fbf591fb63318d766c330841fc23a99bfe5182319f0c60c7ef7",
    "run.sqlite3": "31eb5c24dfe19f556b43dfe30be4d0168dc1baffde8666726c5db826ea567af3",
    "concurrency.json": "fb205d56f4fea42623b44969c8096c81a26a16556ebf1b05c89996b7218ad4d3",
}
SEED = 42
PASS_COUNT = 20
OBSERVATIONS = {0: 1, 1: 1, 2: 2, 4: 8, 8: 8, 16: 8, 32: 8, 64: 8}


class WindowEnded(Exception):
    """The next request would consume the recovery reserve."""


def order_bank(key, k):
    original = tuple(range(k))
    orders = [original]
    if k <= 2:
        if k == 2:
            orders.append(original[::-1])
        return None, orders
    seed = hashlib.sha256(canonical_json([SEED, *key, k]).encode()).hexdigest()
    rng = random.Random(int(seed, 16))
    while len(orders) < OBSERVATIONS[k]:
        order = tuple(rng.sample(original, k))
        if order not in orders:
            orders.append(order)
    return seed, orders


def generation_phase(key):
    dataset, _, _, _, k, order_id = key
    if order_id == 0:
        return "original"
    return "g0" if dataset == "hotpotqa" and k == K and order_id < 4 else "g2"


def build_bank(original, formal_g0):
    bank = {}
    for key, (question, hits, context) in original.items():
        k = context["k"]
        seed, orders = order_bank(question_key(question), k)
        if key[0] == "hotpotqa" and k == K:
            g0_seed, expected = make_orders(hits, question_key(question), SEED)
            if (seed != g0_seed or [[hits[i] for i in order] for order in orders[:4]] != expected
                    or [formal_g0[(*key[:-1], j)][1] for j in range(4)] != expected):
                raise ValueError(f"G2 bank differs from formal G0 order: {key}")
        for order_id, order in enumerate(orders):
            observation = (*key[:-1], order_id)
            if order_id == 0:
                bank[observation] = (question, hits, context)
                continue
            paragraphs = [hits[index] for index in order]
            ordered_context = dict(context, order_id=order_id, order_seed=seed,
                                   paragraph_ids=[hit["id"] for hit in paragraphs],
                                   original_ranks=[hit["rank"] for hit in paragraphs])
            if generation_phase(observation) == "g0" and formal_g0[observation][2] != ordered_context:
                raise ValueError(f"G0 context differs from the frozen experiment: {observation}")
            bank[observation] = (question, paragraphs, ordered_context)
    if Counter(map(generation_phase, bank)) != {"original": 8000, "g0": 600, "g2": 35400}:
        raise ValueError("Expected 44,000 unique observations with 600 G0 perturbations")
    return bank


def resolve(cache, output):
    baseline = cache / BASELINE
    if any(sha256(baseline / name) != digest for name, digest in BASELINE_SHA.items()):
        raise ValueError("Frozen V6 baseline artifacts differ")
    source = read_json(baseline / "manifest.json")
    checked, questions, _, original, _, tokenizer = resolve_run(cache, baseline)
    probe = read_json(baseline / "concurrency.json")
    if (source["config_id"] != READER_CONFIG or checked["config_id"] != READER_CONFIG
            or source["config"] != checked["config"] or source["run_id"] != BASELINE
            or probe["selected_workers"] != 1 or probe["config_id"] != READER_CONFIG):
        raise ValueError("The original V6 Reader configuration or serial schedule differs")
    g0, _, _, contexts = load_inputs("g0", cache / "g1-tfds-20230601.en-001",
                                     cache / "g0/p3-provisional-001", output.name)
    bank = build_bank(original, {prediction_key(item[2], READER): item for item in contexts})
    protocol_files = (Path(__file__), Path(__file__).with_name("formal_original_report.py"),
                      Path(__file__).with_name("formal_report.py"), Path(__file__).with_name("audit_p3.py"))
    config = dict(experiment="formal-v6-g0-g2", baseline=BASELINE_SHA, reader_config_id=READER_CONFIG,
                  formal_g0_config_id=g0["config_id"], generation=source["config"]["generation"],
                  prompt=source["config"]["prompt"], scoring_policy=source["config"]["scoring_policy"],
                  deployment_sha256=source["config"]["deployment_sha256"], workers=1, seed=SEED,
                  observations={str(k): n for k, n in OBSERVATIONS.items()}, g0_pass_count=PASS_COUNT,
                  group_a=[0, 1, 2, 3], group_b=[4, 5, 6, 7], shared_low_budgets=[0, 1, 2],
                  frames_scoring="existing string scores and full raw output",
                  source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in protocol_files})
    manifest = dict(run_id=output.name, config_id=config_id(config), config=config)
    return baseline, source, manifest, questions, bank, tokenizer


def fields(manifest):
    return dict(run_id=manifest["run_id"], config_id=manifest["config_id"], reader_config_id=READER_CONFIG)


def settings_for(manifest):
    generation = manifest["config"]["generation"]
    return generation["readers"][READER], generation["decode"]["max_tokens"], generation["timeout_seconds"]


def prepare(output, baseline, source, journal, manifest, questions, bank, tokenizer):
    settings, maximum, _ = settings_for(manifest)
    original = {key for key in bank if generation_phase(key) == "original"}
    timings = defaultdict(lambda: Counter(requests=0, tokens=0, seconds=0))
    imported = {}
    with closing(sqlite3.connect((baseline / "run.sqlite3").as_uri() + "?mode=ro", uri=True)) as db:
        if (db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
                or json.loads(db.execute("SELECT manifest FROM run").fetchone()[0]) != source):
            raise ValueError("V6 baseline journal failed integrity or manifest check")
        for encoded, attempt, record in db.execute(
                "SELECT key, attempt, record FROM attempts WHERE kind='prediction' ORDER BY key, attempt"):
            key, row = tuple(json.loads(encoded)), json.loads(record)
            if (key not in original or key in imported or row["run_id"] != BASELINE
                    or row["config_id"] != READER_CONFIG or row["workers"] != 1):
                raise ValueError(f"Unexpected original-order row: {key}")
            audit_prediction(row, bank[key], tokenizer, settings, maximum)
            if row["acc"] is None:
                continue
            imported[key] = row["input_tokens"]
            if row["observation_source"] == "new":
                cell = timings[key[0], key[-2]]
                cell.update(requests=1, tokens=row["input_tokens"], seconds=row["request_seconds"])
            journal.append("prediction", key, row | fields(manifest) | dict(
                phase="original", observation_source="historical",
                origin=dict(run_id=BASELINE, config_id=READER_CONFIG, attempt=attempt)))
    if original != imported.keys() or sum(cell["requests"] for cell in timings.values()) != 7700:
        raise ValueError("Expected all 8,000 original slots and 7,700 serial timing samples")
    export_json(output / "questions.jsonl", questions, lines=True)
    totals = defaultdict(lambda: Counter(requests=0, tokens=0, seconds=0))

    def plan():
        for index, (key, (question, hits, context)) in enumerate(bank.items(), 1):
            size = imported[key] if key in imported else len(
                chat_token_ids(tokenizer, prompt_messages(question["question"], hits)))
            if size + maximum > settings["context_limit"]:
                raise ValueError(f"Prompt length {size} exceeds the frozen context limit: {key}")
            cell = timings[key[0], key[-2]]
            phase = generation_phase(key)
            totals[phase, key[-2]].update(requests=1, tokens=size, seconds=size * cell["seconds"] / cell["tokens"])
            order_id = key[-1]
            groups = ["A", "B"] if key[-2] <= 2 else ["A" if order_id < 4 else "B"]
            yield dict(**context, phase=phase, g2_groups=groups, prompt_tokens=size)
            if index % 4000 == 0:
                print(f"Tokenized {index:,}/{len(bank):,} planned observations", flush=True)

    export_json(output / "contexts.jsonl", plan(), lines=True)
    export_json(output / "input_profile.json", dict(
        **fields(manifest), timing_source=BASELINE, serial_samples=7700,
        method="per dataset and k, serial sum(request_seconds) / sum(input_tokens) times exact planned input tokens",
        cells=[dict(phase=phase, k=k, **cell) for (phase, k), cell in sorted(totals.items())]))
    export_json(output / "manifest.json", manifest)
    print(f"Prepared {len(bank):,} V6 slots, including {len(imported):,} verified original imports", flush=True)


def g0_report(output, journal, manifest, g0, tokenizer):
    settings, maximum, _ = settings_for(manifest)
    latest, attempts = {}, []
    for encoded, record in journal.db.execute(
            "SELECT key, record FROM attempts WHERE kind='prediction' AND json_extract(record, '$.phase') "
            "IN ('original', 'g0') AND json_extract(record, '$.dataset')='hotpotqa' "
            "AND json_extract(record, '$.k')=8 ORDER BY key, attempt"):
        key, row = tuple(json.loads(encoded)), json.loads(record)
        if (key not in g0 or (key in latest and latest[key]["acc"] is not None)
                or any(row[name] != value for name, value in fields(manifest).items())
                or row["phase"] != generation_phase(key) or row["workers"] != 1):
            raise ValueError(f"Invalid G0 journal row: {key}")
        audit_prediction(row, g0[key], tokenizer, settings, maximum)
        latest[key] = row
        if generation_phase(key) == "g0":
            attempts.append(row)
    questions = [q for key, (q, _, _) in g0.items() if key[-1] == 0]
    flips, report = summarize_reader(questions, READER, latest, attempts)
    report.update(detailed_cost(list(latest.values()), attempts))
    gate = "INCOMPLETE"
    if report["complete_questions"] == 200:
        grouped = [[latest[(*question_key(q), READER, K, order)] for order in range(4)] for q in questions]
        report["quality_ci95"] = bootstrap_intervals(grouped)
        gate = "PASS" if report["flip_count"] >= PASS_COUNT else "FAIL"
    export_json(output / "g0_per_question.jsonl", flips, lines=True)
    export_json(output / "g0_summary.json", dict(**fields(manifest), gate=gate, threshold=PASS_COUNT, **report))
    print(f"G0 {gate}: {report['flip_count']}/{report['complete_questions']} complete questions flipped "
          f"({report['valid_observations']}/800 scored)", flush=True)
    return gate


def make_client(output, manifest, tokenizer, deadline):
    settings, maximum, timeout = settings_for(manifest)
    env = settings["api_key_env"]
    api_key = os.environ[env] if env else None
    live = check_service(settings, tokenizer.tokenizer, api_key)
    messages = prompt_messages("Was this sentence used for tokenization?", [])
    ids = chat_token_ids(tokenizer, messages)
    endpoint = settings["url"].rstrip("/").removesuffix("/v1")
    probe = request_json(f"{endpoint}/tokenize", dict(model=settings["model"], messages=messages,
                                                     add_generation_prompt=True), 8, api_key)
    if probe["tokens"] != ids:
        raise ValueError("Service and client V6 chat token IDs differ")
    export_json(output / f"service-{time.time_ns()}.json", dict(**live, v6_tokenizer_probe=probe))
    reader = OpenAIReader(settings, tokenizer, maximum, timeout, api_key)

    def observe(item):
        if time.time() + timeout + 15 >= deadline:
            raise WindowEnded
        question, hits, _ = item
        return p3_score_observation(reader.observe(question, hits))

    return observe


def generate(journal, items, client, run_fields):
    saved = {tuple(json.loads(key)): status for key, status in journal.db.execute(
        "SELECT key, json_extract(record, '$.status') FROM attempts WHERE kind='prediction' "
        "AND (key, attempt) IN (SELECT key, max(attempt) FROM attempts WHERE kind='prediction' GROUP BY key)")}
    pending = [key for key in items if key not in saved or saved[key] in RETRYABLE_GENERATION]
    phase = run_fields["phase"]
    print(f"{phase}: {len(pending):,} of {len(items):,} pending (workers=1)", flush=True)
    failures = 0
    for index, key in enumerate(pending, 1):
        row = client(items[key])
        journal.append("prediction", key, dict(**run_fields, **items[key][2], reader=READER, prompt="v6",
                                               observation_source="new", workers=1, **row))
        saved[key] = row["status"]
        failures = failures + 1 if row["status"] in RETRYABLE_GENERATION else 0
        if index % 100 == 0 or index == len(pending):
            print(f"{phase}: {index:,}/{len(pending):,} requests recorded", flush=True)
        if failures >= 3 or row["status"] == "input_overflow":
            print(f"{phase}: paused after {row['status']} on {key}", flush=True)
            break
    return all(saved.get(key) in ("ok", "truncated", "format_error") for key in items)


def report_progress(output, journal, bank, manifest, tokenizer, g0):
    settings, maximum, _ = settings_for(manifest)
    counts = Counter()
    scored = Counter()
    previous = None
    terminal = False
    for encoded, record in journal.db.execute(
            "SELECT key, record FROM attempts WHERE kind='prediction' ORDER BY key, attempt"):
        key, row = tuple(json.loads(encoded)), json.loads(record)
        phase = generation_phase(key)
        if (key not in bank or (key == previous and terminal)
                or any(row[name] != value for name, value in fields(manifest).items())
                or row["phase"] != phase or row["workers"] != 1):
            raise ValueError(f"Invalid perturbation journal row: {key}")
        audit_prediction(row, bank[key], tokenizer, settings, maximum)
        counts[phase, row["status"]] += 1
        terminal = row["acc"] is not None
        if terminal:
            scored[phase] += 1
        previous = key
    gate = g0_report(output, journal, manifest, g0, tokenizer)
    if gate != "PASS" and any(phase == "g2" for phase, _ in counts):
        raise ValueError("G2 requests recorded before G0 passed")

    def predictions():
        for attempt, record in journal.db.execute(
                "SELECT attempt, record FROM attempts WHERE (kind, key, attempt) IN "
                "(SELECT kind, key, max(attempt) FROM attempts WHERE kind='prediction' GROUP BY kind, key) ORDER BY key"):
            yield dict(json.loads(record), attempt=attempt)

    export_json(output / "predictions.jsonl", predictions(), lines=True)
    export_json(output / "summary.json", dict(
        **fields(manifest), g0_gate=gate, g2_expected=44000, scored=sum(scored.values()),
        scored_by_phase=scored, attempt_status=[dict(phase=phase, status=status, count=count)
                                               for (phase, status), count in sorted(counts.items())]))
    print(f"Audited {sum(scored.values()):,}/44,000 unique scored observations. G0 {gate}.", flush=True)


def run(args):
    output = args.output.resolve()
    baseline, source, manifest, questions, bank, tokenizer = resolve(args.cache.resolve(), output)
    g0 = {key: item for key, item in bank.items()
          if key[0] == "hotpotqa" and key[-2] == K and key[-1] < 4}
    with open_run(output, manifest, not args.prepare) as (journal, stored):
        if args.prepare:
            prepare(output, baseline, source, journal, stored, questions, bank, tokenizer)
            return 0
        if read_json(output / "manifest.json") != stored or not (output / "input_profile.json").is_file():
            raise ValueError("Incomplete or inconsistent CPU preparation")
        if args.report:
            if journal.db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("Journal integrity check failed")
            report_progress(output, journal, bank, stored, tokenizer, g0)
            return 0
        gate = g0_report(output, journal, stored, g0, tokenizer)
        if gate == "FAIL":
            return 3
        scored = journal.db.execute(
            "SELECT count(DISTINCT key) FROM attempts WHERE kind='prediction' AND "
            "json_extract(record, '$.acc') IS NOT NULL").fetchone()[0]
        if scored == len(bank):
            if gate != "PASS":
                raise ValueError("A complete bank requires a passing G0")
            return 0
        client = make_client(output, stored, tokenizer, args.deadline_epoch)
        if gate == "INCOMPLETE":
            pending = {key: item for key, item in g0.items() if key[-1] != 0}
            pilot_keys = set(sorted(question_key(q) for q in questions if q["dataset"] == "hotpotqa")[:5])
            pilot = {key: item for key, item in pending.items() if key[:3] in pilot_keys}
            g0_fields = dict(**fields(stored), phase="g0")
            if not generate(journal, pilot, client, g0_fields):
                return 2
            generate(journal, pending, client, g0_fields)
            gate = g0_report(output, journal, stored, g0, tokenizer)
            if gate != "PASS":
                return 3 if gate == "FAIL" else 2
        g2 = {key: item for key, item in bank.items() if generation_phase(key) == "g2"}
        return 0 if generate(journal, g2, client, dict(**fields(stored), phase="g2")) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "tokenes_r/cache")
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--report", action="store_true")
    action.add_argument("--deadline-epoch", type=int)
    args = parser.parse_args()
    if args.deadline_epoch is not None and args.deadline_epoch <= time.time():
        parser.error("The authorized generation deadline has already passed")
    try:
        return run(args)
    except WindowEnded:
        print("Stopped before the protected recovery deadline; committed observations are resumable.", flush=True)
        return 4
    except (OSError, ServiceError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
