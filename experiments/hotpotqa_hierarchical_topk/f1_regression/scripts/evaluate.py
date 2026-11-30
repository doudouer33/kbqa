"""Evaluate offline policies using only the frozen per-question outcome matrix."""

import argparse
import csv
import json
from itertools import product

import numpy as np

from common import (
    CLASSES, DIRS, PARENT, atomic_json, dataset_splits, freeze_json, paths, provenance,
    read_json, regression_metrics, require, select_epsilon,
)
from evidence import evidence_recall
from figures import budget_plot, epsilon_plots, loss_plot, regression_plots, shuffle_plot
from policies import (
    DYNAMIC, EVIDENCE_COUNT, EVIDENCE_MEAN, EVIDENCE_MISSING, METRICS, ORACLE, SHUFFLE, TYPE_RULE, best_epsilon,
    best_type_rule, matched_budget, outcome, pareto_flags, points, shuffle, type_actions, upper_hull,
)
from protocol import epsilon_grid, evaluation_protocol, load_predictions, selected_policy
from analyze_labels import select_k
from training_common import EXPERIMENTS, write_csv

TYPE_FIELDS = ("k_bridge", "k_comparison")


def csv_rows(split, rows, fields):
    return [{"split": split, **{name: row.get(name) for name in fields},
             **{name: row[name] for name in METRICS},
             **{name: val for name, val in row.items() if name.startswith(("delta_f1_", "interpolated_f1_"))},
             **{name: row.get(name) for name in (EVIDENCE_MEAN, EVIDENCE_COUNT, EVIDENCE_MISSING)},
             "selected_k_distribution": json.dumps(row["selected_k_distribution"], separators=(",", ":"))}
            for row in rows]


def historical(split, fixed, add_budget):
    historical_csv = PARENT / "runs/evaluation" / DIRS[split] / "results.csv"
    if not historical_csv.exists():
        return {}, None
    with historical_csv.open(newline="", encoding="utf-8") as stream:
        raw = {row["method"]: row for row in csv.DictReader(stream)}
    for k, recomputed in zip(CLASSES, fixed):
        row = raw[f"Fixed k={k}"]
        require(row["split"] == split and int(row["sample_count"]) == sum(recomputed["selected_k_distribution"].values())
                and all(abs(float(row[field]) - recomputed[field]) < 1e-12 for field in METRICS),
                "Historical results do not match this split's fixed controls")
    baselines = {}
    for method in EXPERIMENTS:
        row = raw[method]
        distribution = json.loads(row["selected_k_distribution"])
        require(row["split"] == split and int(row["sample_count"]) == int(sum(distribution.values()))
                == sum(fixed[0]["selected_k_distribution"].values()), f"Historical {method} count differs")
        baselines[method] = add_budget({**{field: float(row[field]) for field in METRICS},
                                        "selected_k_distribution": {str(k): distribution[str(k)] for k in CLASSES}})
    return baselines, provenance(historical_csv)


def evaluate(spec, split):
    if split == "test":
        frozen = selected_policy(spec)
    rows, cohort = dataset_splits(spec, (split,))[split]
    predicted = load_predictions(spec, split, rows)
    actual = cohort.f1[:, CLASSES]
    regression = regression_metrics(actual, predicted)
    evidence, evidence_report = evidence_recall(spec, rows)

    def measure(selected):
        return outcome(spec, cohort, evidence, selected)

    fixed = [measure(np.full(len(rows), k)) for k in CLASSES]
    fixed_line = points(fixed)
    require(all(a[0] < b[0] for a, b in zip(fixed_line, fixed_line[1:])), "Expected increasing costs with fixed k")
    hull = upper_hull(fixed_line)

    def add_budget(row):
        return {**row, **matched_budget(row, fixed_line, hull)}

    if split == "val":
        epsilon_rows = [{"epsilon": eps, **add_budget(measure(select_epsilon(predicted, eps)))}
                        for eps in epsilon_grid(spec)]
        type_rows = [{"k_bridge": bridge, "k_comparison": comp, **add_budget(measure(type_actions(cohort, bridge, comp)))}
                     for bridge, comp in product(CLASSES, repeat=2)]
        for row, flag in zip(type_rows, pareto_flags(type_rows)):
            row["pareto_frontier"] = flag
        picked_epsilon, picked_rule = best_epsilon(epsilon_rows), best_type_rule(type_rows)
        frozen = {
            "selection_split": "val",
            "protocol": evaluation_protocol(spec),
            "validation_prediction_manifest": provenance(spec.output(split) / "prediction_manifest.json"),
            "epsilon": picked_epsilon["epsilon"],
            "type_rule": {name: picked_rule[name] for name in TYPE_FIELDS},
            "validation_selection_metrics": {
                "bert": {name: picked_epsilon[name] for name in METRICS},
                "type_rule": {name: picked_rule[name] for name in METRICS},
            },
        }

    selected = select_epsilon(predicted, frozen["epsilon"])
    dynamic = {"epsilon": frozen["epsilon"], **add_budget(measure(selected))}
    rule = {**frozen["type_rule"], **add_budget(measure(type_actions(cohort, frozen["type_rule"]["k_bridge"],
                                                                    frozen["type_rule"]["k_comparison"])))}
    oracle = add_budget(measure(select_k(cohort.f1, cohort.tokens, CLASSES, spec.selection["tie_atol"])))
    random = shuffle(spec, cohort, evidence, selected, dynamic, fixed_line, hull)
    shuffled = {field: stats["mean"] for field, stats in random["metrics"].items()}
    shuffled["selected_k_distribution"] = random["fixed_selected_k_counts_per_repeat"]
    prior, prior_source = historical(split, fixed, add_budget)
    results = {**{f"Fixed k={k}": add_budget(row) for k, row in zip(CLASSES, fixed)}, DYNAMIC: dynamic,
               TYPE_RULE: rule, SHUFFLE: shuffled, **prior, ORACLE: oracle}

    output = spec.output(split)
    figures = output / "figures"
    atomic_json(output / "regression_metrics.json", regression)
    atomic_json(output / "shuffle_metrics.json", random)
    atomic_json(output / "evidence_coverage.json", evidence_report)
    atomic_json(output / "comparison_sources.json", {
        "historical_classification_results": prior_source,
        "fixed_line": [{"k": k, "mean_context_tokens": x, "mean_f1": y} for k, (x, y) in zip(CLASSES, fixed_line)],
        "fixed_upper_hull": [{"mean_context_tokens": x, "mean_f1": y} for x, y in hull],
        "shuffle_matched_cost": "mean of per-permutation baseline F1 and delta",
        "sample_count": len(rows),
    })
    all_rows = [{"method": method, "sample_count": len(rows),
                 "repeats": random["repeats"] if method == SHUFFLE else 1, **row} for method, row in results.items()]
    write_csv(output / "results.csv", csv_rows(split, all_rows, ("method", "sample_count", "repeats", "epsilon", *TYPE_FIELDS)))

    title = DIRS[split].capitalize()
    shuffle_plot(figures, title, dynamic, random)
    if split == "val":
        for row in epsilon_rows:
            row["selected_policy"] = row["epsilon"] == frozen["epsilon"]
        for row in type_rows:
            row["selected_policy"] = all(row[name] == frozen["type_rule"][name] for name in TYPE_FIELDS)
        write_csv(output / "epsilon_sweep.csv", csv_rows(split, epsilon_rows, ("epsilon", "selected_policy")))
        write_csv(output / "type_rule_sweep.csv",
                  csv_rows(split, type_rows, (*TYPE_FIELDS, "pareto_frontier", "selected_policy")))
        budget_plot(figures, title, fixed, hull, results, epsilon_rows, type_rows)
        epsilon_plots(figures, epsilon_rows, frozen["epsilon"])
        regression_plots(figures, actual, predicted, regression)
        loss_plot(read_json(spec.training / "history.json")["history"], spec.training / "figures")
        freeze_json(output / "selected_policy.json", frozen)
    else:
        budget_plot(figures, title, fixed, hull, results)
    print(f"{title}: n={len(rows)}, epsilon={frozen['epsilon']:.2f}, type rule={frozen['type_rule']}, "
          f"BERT F1={dynamic['mean_f1']:.6f}, tokens={dynamic['mean_context_tokens']:.3f}, "
          f"score={dynamic['score']:.6f}, hull delta={dynamic['delta_f1_fixed_upper_hull']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=tuple(DIRS), required=True)
    evaluate(paths(), parser.parse_args().split)


if __name__ == "__main__":
    main()
