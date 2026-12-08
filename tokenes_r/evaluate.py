"""G0 final-line scoring and flip statistics."""

import re
from collections import Counter
from math import sqrt
from statistics import NormalDist

from official_evaluation.hotpotqa.hotpot_evaluate_v1 import (
    exact_match_score,
    f1_score,
    normalize_answer,
)

from .data import K, ORDER_COUNT, question_key

SCORING_POLICY = "strict-final-line/exclude-unscored-candidate"
P3_SCORING_POLICY = "strict-final-line/p3-provisional-v1"
RETRYABLE_GENERATION = frozenset({"api_error", "abnormal_finish", "token_mismatch", "missing_usage"})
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


def p3_score_observation(row):
    if row["status"] in ("ok", "format_error", "truncated"):
        if row["token_check"] != "match" or row["output_tokens"] is None:
            row.update(status="missing_usage", acc=None, em=None, f1=None,
                       error="engine input or output token count missing")
        elif row["status"] in ("format_error", "truncated"):
            row.update(acc=0, em=0, f1=0.0)
    return row


def wilson_95(successes, total):
    if not total:
        return None
    z = NormalDist().inv_cdf(0.975)
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    half_width = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return [max(0.0, center - half_width), min(1.0, center + half_width)]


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
        reported_attempt_output_tokens=sum(output_counts),
        attempts_with_output_usage=len(output_counts),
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
    valid = [row for row in observed if row["acc"] is not None]
    format_errors = status_counts["format_error"]
    stop_count = status_counts["ok"] + format_errors
    complete_rows = [row["acc_by_order"] for row in per_question if row["complete"]]
    transitions = Counter(
        f"{acc[0]}_to_{perturbed}"
        for acc in complete_rows for perturbed in acc[1:] if acc[0] != perturbed
    )
    complete = [row["flip"] for row in per_question if row["complete"]]
    quality = {}
    for label, rows in (
        ("all", valid),
        ("original", [row for row in valid if row["order_id"] == 0]),
        ("perturbed", [row for row in valid if row["order_id"] != 0]),
    ):
        quality[label] = dict(denominator=len(rows), correct=sum(row["acc"] for row in rows), **{
            metric: mean([row[metric] for row in rows]) for metric in ("acc", "em", "f1")
        })
    costs = {}
    for field in ("input_tokens", "engine_input_tokens", "output_tokens", "cached_input_tokens"):
        counts = [row[field] for row in observed if row[field] is not None]
        costs[field] = dict(denominator=len(counts), total=sum(counts) if counts else None, mean=mean(counts))
    return per_question, dict(
        expected_questions=len(questions), expected_observations=expected,
        observed=len(observed), valid_observations=len(valid), status_counts=dict(status_counts),
        complete_questions=len(complete), incomplete_questions=len(questions) - len(complete),
        flip_count=sum(complete), flip_rate=mean(complete),
        flip_wilson_95=wilson_95(sum(complete), len(complete)),
        original_to_perturbed={name: transitions[name] for name in ("0_to_1", "1_to_0")},
        format_error=dict(count=format_errors, denominator=stop_count,
                          rate=format_errors / stop_count if stop_count else None),
        quality=quality, tokens=costs,
        token_check_counts=dict(Counter(row["token_check"] for row in observed)),
        **request_cost(attempts),
    )
