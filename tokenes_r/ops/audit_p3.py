"""Verify the completed P3 provisional journal and derive question-level statistics."""

import argparse
import json
import random
import sqlite3
from collections import Counter
from contextlib import closing
from math import isclose
from pathlib import Path
from statistics import mean, median, quantiles

from tokenes_r.adapters import chat_token_ids, load_tokenizer, prompt_messages
from tokenes_r.data import K, ORDER_COUNT, make_orders, question_key, validate_hits
from tokenes_r.evaluate import P3_SCORING_POLICY, extract_answer, score, wilson_95
from tokenes_r.storage import Journal, config_id, export_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def bootstrap_intervals(questions):
    """Resample whole rows of per-question metric means within each group."""
    rng = random.Random(42)
    resamples = [rng.choices(range(len(questions)), k=len(questions)) for _ in range(2000)]
    groups = {}
    for name, orders in (("all", slice(None)), ("original", slice(1)), ("perturbed", slice(1, None))):
        groups[name] = {}
        for metric in ("acc", "em", "f1"):
            values = [mean(row[metric] for row in question[orders]) for question in questions]
            distributions = [sum(values[index] for index in resample) / len(values) for resample in resamples]
            cuts = quantiles(distributions, n=40, method="inclusive")
            groups[name][metric] = [cuts[0], cuts[-1]]
    return groups


def audit_run(run, sample, reference, selected):
    output = read_json(run / "summary.json")
    manifest = read_json(run / "manifest.json")
    frozen = read_json(sample)
    config = manifest["config"]
    p2 = read_json(reference)["config"]
    questions = read_lines(run / "questions.jsonl")
    assert config_id(config) == manifest["config_id"] == output["config_id"]
    assert output["scope"] == "provisional" and output["gate_status"] == "NOT_EVALUATED"
    assert config["scoring_policy"] == P3_SCORING_POLICY and config["data"] == frozen
    assert len(questions) == len(set(frozen["qids"])) == 200
    assert [question["qid"] for question in questions] == frozen["qids"]
    for field in ("retrieval", "perturbation", "generation", "prompt"):
        assert config[field] == p2[field], f"P2 setting changed: {field}"

    with closing(sqlite3.connect(f"{(run / 'run.sqlite3').resolve().as_uri()}?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        journal = Journal(db)
        retrieval, predictions = journal.latest("retrieval"), journal.latest("prediction")
        retrieval_attempts, attempts = journal.history("retrieval"), journal.history("prediction")
        saved_manifest = json.loads(db.execute("SELECT manifest FROM run").fetchone()[0])
    assert manifest == saved_manifest
    assert len(retrieval) == len(retrieval_attempts) == 200
    for filename, rows in (("retrieval", retrieval), ("predictions", predictions)):
        assert read_lines(run / f"{filename}.jsonl") == list(rows.values())
    for row in [*retrieval_attempts, *attempts]:
        assert row["config_id"] == manifest["config_id"] and row["run_id"] == manifest["run_id"]

    contexts = read_lines(run / "contexts.jsonl")
    assert len(contexts) == 800
    context_map = {(*question_key(row), row["order_id"]): row for row in contexts}
    assert len(context_map) == 800
    scored = {(row["reader"], *question_key(row)): row for row in read_lines(run / "per_question.jsonl")}
    assert len(scored) == len(questions) * 2
    assert len(predictions) == len(contexts) * len(selected)
    tokenizers = {
        reader: load_tokenizer(config["generation"]["readers"][reader]["tokenizer"]["path"])
        for reader in selected
    }
    observations = {reader: [] for reader in selected}
    cross_reader_ids_match = len(selected) == 2
    for question in questions:
        key = question_key(question)
        cached = retrieval[key]
        assert cached["status"] == "ok" and cached["attempt"] == 1
        hits = cached["hits"]
        validate_hits(hits, K)
        seed, orders = make_orders(hits, key, config["perturbation"]["seed"])
        for reader in selected:
            rows = []
            for order_id, paragraphs in enumerate(orders):
                context = context_map[(*key, order_id)]
                row = predictions[(*key, reader, K, order_id)]
                for field in ("k", "order_id", "order_seed", "paragraph_ids", "original_ranks"):
                    assert context[field] == row[field], (key, reader, order_id, field)
                assert row["order_seed"] == seed
                assert row["paragraph_ids"] == [hit["id"] for hit in paragraphs]
                assert row["original_ranks"] == [hit["rank"] for hit in paragraphs]
                messages = prompt_messages(question["question"], paragraphs)
                assert messages == row["messages"]
                ids = chat_token_ids(tokenizers[reader], messages)
                assert ids == row["prompt_token_ids"]
                assert len(ids) == row["input_tokens"] == row["engine_input_tokens"] and row["token_check"] == "match"
                response = row["raw_response"]
                choice, = response["choices"]
                assert response["model"] == config["generation"]["readers"][reader]["model"]
                assert choice["text"] == row["prediction"] and choice["finish_reason"] == row["finish_reason"]
                assert response["usage"] == row["usage"]
                assert response["usage"]["completion_tokens"] == row["output_tokens"]
                assert row["cached_input_tokens"] in (None, 0)
                assert row["finish_reason"] in ("stop", "length")
                answer = extract_answer(choice["text"]) if row["finish_reason"] == "stop" else None
                assert row["extracted_answer"] == answer
                status = ("truncated" if row["finish_reason"] == "length"
                          else "ok" if answer is not None else "format_error")
                assert row["status"] == status
                expected = score(answer, question["answers"]) if answer is not None else dict(acc=0, em=0, f1=0)
                assert expected == {metric: row[metric] for metric in expected}
                if cross_reader_ids_match:
                    cross_reader_ids_match = ids == predictions[(*key, selected[0], K, order_id)]["prompt_token_ids"]
                rows.append(row)
            acc = [row["acc"] for row in rows]
            flip = int(set(acc) == {0, 1})
            assert scored[(reader, *key)]["acc_by_order"] == acc
            assert scored[(reader, *key)]["flip"] == flip and scored[(reader, *key)]["complete"]
            observations[reader].append(rows)

    report = dict(scope="provisional", run_id=manifest["run_id"], config_id=manifest["config_id"],
                  git_commit=manifest["git_commit"], verified_retrieval_attempts=len(retrieval_attempts),
                  cross_reader_prompt_token_ids_identical=cross_reader_ids_match if len(selected) == 2 else None,
                  readers={})
    for reader, per_question in observations.items():
        expected_count = len(questions) * ORDER_COUNT
        final = [row for rows in per_question for row in rows]
        history = [row for row in attempts if row["reader"] == reader]
        summary = output["readers"][reader]
        status_counts = dict(Counter(row["status"] for row in history))
        assert summary["observed"] == summary["valid_observations"] == len(final) == expected_count
        assert summary["request_attempts"] == len(history)
        assert summary["attempt_status_counts"] == status_counts
        assert summary["complete_questions"] == len(per_question)
        flip_count = sum(len({row["acc"] for row in rows}) == 2 for rows in per_question)
        assert flip_count == summary["flip_count"]
        assert wilson_95(flip_count, len(per_question)) == summary["flip_wilson_95"]
        groups = {
            "all": final,
            "original": [rows[0] for rows in per_question],
            "perturbed": [row for rows in per_question for row in rows[1:]],
        }
        for group, rows in groups.items():
            stored = summary["quality"][group]
            assert stored["denominator"] == len(rows)
            for metric in ("acc", "em", "f1"):
                assert isclose(stored[metric], mean(row[metric] for row in rows))
        for field in ("input_tokens", "output_tokens", "engine_input_tokens"):
            assert summary["tokens"][field]["total"] == sum(row[field] for row in final)
        final_statuses = Counter(row["status"] for row in final)
        assert summary["format_error"]["count"] == final_statuses["format_error"]
        assert summary["format_error"]["denominator"] == final_statuses["ok"] + final_statuses["format_error"]
        latencies = [row["request_seconds"] for row in final]
        reported_attempt_input = [row["engine_input_tokens"] for row in history if row["engine_input_tokens"] is not None]
        report["readers"][reader] = dict(
            **summary, retries=len(history) - expected_count,
            submitted_attempt_input_tokens=sum(
                row["prompt_tokens"] for row in history if row["request_started_at"] is not None
            ),
            reported_attempt_engine_input_tokens=sum(reported_attempt_input),
            attempts_with_engine_input_usage=len(reported_attempt_input),
            latency_seconds=dict(mean=mean(latencies), median=median(latencies),
                                 p95=quantiles(latencies, n=20, method="inclusive")[-1],
                                 min=min(latencies), max=max(latencies)),
            quality_cluster_bootstrap_95=bootstrap_intervals(per_question),
        )
    if "14b" in selected:
        report["14b_at_least_20_flips_in_200"] = report["readers"]["14b"]["flip_count"] >= 20
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--p2-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("7b", "both"), default="both")
    args = parser.parse_args()
    selected = ("7b",) if args.stage == "7b" else ("7b", "14b")
    report = audit_run(args.run, args.sample, args.p2_manifest, selected)
    export_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
