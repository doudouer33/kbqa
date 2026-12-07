"""G0 final-line scoring and flip statistics."""

import re
from collections import Counter

from official_evaluation.hotpotqa.hotpot_evaluate_v1 import (
    exact_match_score,
    f1_score,
    normalize_answer,
)

from .data import K, ORDER_COUNT, question_key

ANSWER_PREFIX = "Final answer:"
ANSWER_MARKER = re.compile(r"^Final answer\s*:", re.IGNORECASE)


def extract_answer(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not lines[-1].startswith(ANSWER_PREFIX):
        return None
    if sum(bool(ANSWER_MARKER.match(line)) for line in lines) != 1:
        return None
    return lines[-1][len(ANSWER_PREFIX):].strip() or None


def validate_gold(questions):
    for question in questions:
        if not question["answers"] or any(not normalize_answer(answer) for answer in question["answers"]):
            raise ValueError(f"empty normalized gold answer for qid {question['qid']!r}")


def score(answer, golds):
    normalized = normalize_answer(answer)
    normalized_golds = [normalize_answer(gold) for gold in golds]
    if not normalized_golds or not all(normalized_golds):
        raise ValueError("G0 cannot score an empty normalized gold answer")
    return dict(
        acc=int(any(gold in normalized for gold in normalized_golds)),
        em=int(any(exact_match_score(answer, gold) for gold in golds)),
        f1=max(f1_score(answer, gold)[0] for gold in golds),
    )


def mean(values):
    return sum(values) / len(values) if values else None


def request_cost(attempts):
    calls = [row for row in attempts if row["request_started_at"] is not None]
    intervals = sorted(
        (row["request_started_at"], row["request_started_at"] + row["request_seconds"])
        for row in calls
    )
    active_seconds = 0.0
    end = 0.0
    for start, stop in intervals:
        active_seconds += max(0.0, stop - max(start, end))
        end = max(end, stop)
    output_counts = [row["output_tokens"] for row in calls if row["output_tokens"] is not None]
    return dict(
        request_attempts=len(calls),
        attempt_status_counts=dict(Counter(row["status"] for row in attempts)),
        mean_request_seconds=mean([row["request_seconds"] for row in calls]),
        active_request_seconds=active_seconds,
        requests_per_active_second=len(calls) / active_seconds if active_seconds else None,
        output_tokens_per_active_second=sum(output_counts) / active_seconds
        if active_seconds and len(output_counts) == len(calls) else None,
    )


def summarize_reader(questions, reader, predictions, attempts):
    per_question = []
    observed = []
    for question in questions:
        rows = [predictions.get((*question_key(question), reader, K, order)) for order in range(ORDER_COUNT)]
        observed.extend(row for row in rows if row is not None)
        acc = [row["acc"] if row is not None else None for row in rows]
        flip = int(set(acc) == {0, 1}) if None not in acc else None
        per_question.append(dict(
            dataset=question["dataset"], split=question["split"], qid=question["qid"], reader=reader,
            acc_by_order=acc, flip=flip, complete=flip is not None,
        ))

    expected = len(questions) * ORDER_COUNT
    status_counts = Counter(row["status"] for row in observed)
    status_counts["missing"] = expected - len(observed)
    valid = [row for row in observed if row["status"] == "ok"]
    complete = [row["flip"] for row in per_question if row["complete"]]
    quality = {}
    for label, rows in (
        ("original", [row for row in valid if row["order_id"] == 0]),
        ("perturbed", [row for row in valid if row["order_id"] != 0]),
    ):
        quality[label] = dict(denominator=len(rows), **{
            metric: mean([row[metric] for row in rows]) for metric in ("acc", "em", "f1")
        })
    costs = {}
    for field in ("input_tokens", "engine_input_tokens", "output_tokens", "cached_input_tokens"):
        counts = [row[field] for row in observed if row[field] is not None]
        costs[field] = dict(denominator=len(counts), mean=mean(counts))
    return per_question, dict(
        expected_questions=len(questions), expected_observations=expected,
        observed=len(observed), valid_observations=len(valid), status_counts=dict(status_counts),
        complete_questions=len(complete), incomplete_questions=len(questions) - len(complete),
        flip_count=sum(complete), flip_rate=mean(complete), quality=quality, tokens=costs,
        token_check_counts=dict(Counter(row["token_check"] for row in observed)),
        **request_cost(attempts),
    )
