"""Offline policy comparisons over the frozen per-question outcome matrix."""

import numpy as np

from common import CLASSES, require
from training_common import e2e, score_key

ORACLE = "Oracle-Candidate"
DYNAMIC = "BERT F1 Regression"
TYPE_RULE = "Type-aware Rule Baseline"
SHUFFLE = "Matched-distribution Shuffle"
METRICS = ("mean_f1", "mean_em", "mean_context_tokens", "mean_selected_k", "score")
EVIDENCE_MEAN = "mean_evidence_recall_lower_bound"
EVIDENCE_COUNT = "evidence_valid_count"
EVIDENCE_MISSING = "evidence_missing_count"


def points(records):
    return [(r["mean_context_tokens"], r["mean_f1"]) for r in records]


def upper_hull(fixed_points):
    by_cost = {}
    for cost, f1 in fixed_points:
        by_cost[cost] = max(f1, by_cost.get(cost, f1))
    hull = []
    for cost, f1 in sorted(by_cost.items()):
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b[0] - a[0]) * (f1 - b[1]) < (b[1] - a[1]) * (cost - b[0]):
                break
            hull.pop()
        hull.append((cost, f1))
    return hull


def interpolate(line, cost):
    if cost < line[0][0] or cost > line[-1][0]:
        return None
    costs, f1s = zip(*line)
    return float(np.interp(cost, costs, f1s))


def matched_budget(row, fixed_line, hull):
    comparisons = {}
    for name, line in (("fixed_adjacent", fixed_line), ("fixed_upper_hull", hull)):
        at_cost = interpolate(line, row["mean_context_tokens"])
        comparisons[f"interpolated_f1_{name}"] = at_cost
        comparisons[f"delta_f1_{name}"] = row["mean_f1"] - at_cost if at_cost is not None else None
    return comparisons


def evidence_stats(evidence):
    available = np.isfinite(evidence)
    n = int(available.sum())
    return {EVIDENCE_MEAN: float(evidence[available].mean()) if n else None,
            EVIDENCE_COUNT: n, EVIDENCE_MISSING: len(evidence) - n}


def outcome(spec, cohort, evidence, selected):
    m = e2e(cohort, selected, spec)
    distribution = m.pop("selected_k_distribution")
    return {**m, **evidence_stats(evidence[np.arange(len(selected)), selected]),
            "selected_k_distribution": {str(k): distribution[k] for k in CLASSES}}


def type_actions(cohort, bridge, comparison):
    return np.where(cohort.types == "bridge", bridge, comparison)


def best_epsilon(sweep):
    return max(sweep, key=lambda row: score_key(row, (row["epsilon"],)))


def best_type_rule(sweep):
    return max(sweep, key=lambda row: score_key(row, (row["k_bridge"], row["k_comparison"])))


def pareto_flags(records):
    return [not any(b_cost <= a_cost and b_f1 >= a_f1 and (b_cost < a_cost or b_f1 > a_f1)
                    for b_cost, b_f1 in points(records)) for a_cost, a_f1 in points(records)]


def stats(samples):
    values = np.asarray([v for v in samples if v is not None], dtype=float)
    return {"mean": float(values.mean()) if len(values) else None,
            "std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "randomization_interval_95": np.quantile(values, [.025, .975]).tolist() if len(values) else None,
            "valid_repeats": len(values)}


def shuffle(spec, cohort, evidence, selected, actual, fixed_line, hull):
    repeats, seed = spec.settings["shuffle_repeats"], spec.settings["shuffle_seed"]
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(repeats):
        row = outcome(spec, cohort, evidence, rng.permutation(selected))
        require(row["selected_k_distribution"] == actual["selected_k_distribution"], "Shuffle counts changed")
        results.append({**row, **matched_budget(row, fixed_line, hull)})
    fields = (*METRICS, EVIDENCE_MEAN, EVIDENCE_COUNT, EVIDENCE_MISSING, *matched_budget(actual, fixed_line, hull))
    distributions = {name: stats([row[name] for row in results]) for name in fields}
    score = actual["score"]
    scores = np.array([row["score"] for row in results])
    percentile = float(100 * ((scores < score).sum() + .5 * (scores == score).sum()) / repeats)
    return {
        "repeats": repeats,
        "seed": seed,
        "metrics": distributions,
        "fixed_selected_k_counts_per_repeat": actual["selected_k_distribution"],
        "actual_minus_shuffle_mean": {name: actual[name] - distributions[name]["mean"]
                                      for name in ("mean_f1", "mean_context_tokens", "score")},
        "actual_score": score,
        "actual_score_midrank_percentile": percentile,
        "actual_score_upper_tail_randomization_p": float((1 + (scores >= score).sum()) / (1 + repeats)),
        "actual_score_shuffles_strictly_below": int((scores < score).sum()),
        "actual_score_shuffles_equal": int((scores == score).sum()),
    }
