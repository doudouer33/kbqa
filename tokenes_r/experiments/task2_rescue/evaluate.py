"""Aggregate the frozen OOF export. Never expose per-query scores in public tables."""
from collections import Counter, defaultdict
import csv
import sys

import numpy as np

from .common import (DATASETS, REPS, SEEDS, check_files, implementation, inventory, key,
                     require, roots, same_keys, savez, seal, sealed, sha, stamp, table, unique)
from .config import COLUMNS, GROUPS, THRESHOLD
from .stats import bootstrap, interval, ranking, ratio, weights, within
from .train import name_for, variants

SCOPE = ("all", *DATASETS)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(path, records):
    def clean(record):
        return {k: "NA" if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v)
                else v for k, v in record.items()}
    table(path, (clean(row) for row in records))


def read_oof(work):
    fit = sealed(work/"fit/complete.json")
    check_files(work/"fit", fit["artifacts"])
    require(fit["frozen"] == sha(work/"freeze.json") and fit["methods"] == 29, "frozen fits")
    groups = defaultdict(list)
    for r in read_csv(work/"fit/oof.csv"):
        require(r["batch"] == "original", "added sample in evaluation")
        groups[r["method"], int(r["seed"])].append(r)
    same_keys(variants(), groups, "OOF variants")
    labels = unique(r for r in read_csv(work/"audit/labels.csv")
                    if r["batch"] == "original" and r["closed"] == "0")
    keys = sorted(labels)
    ds = np.array([q[0] for q in keys])
    fold = np.array([int(labels[q]["fold"]) for q in keys])
    y = np.array([int(labels[q]["z"]) for q in keys])
    za = np.array([int(labels[q]["z_a"]) for q in keys])
    require(len(keys) == 671 and y.sum() == 210 and za.sum() == 259 and (za >= y).all(), "eligibility")
    pred = {}
    for name, seed in variants():
        part = unique(groups[name, seed])
        same_keys(labels, part, "OOF alignment")
        require(all(int(part[q]["z"]) == y[i] and int(part[q]["fold"]) == fold[i]
                    for i, q in enumerate(keys)), "OOF metadata")
        pred[name_for(name, seed)] = np.array([float(part[q]["p"]) for q in keys])
    return keys, ds, fold, y, za, pred


def descriptive(arr):
    arr = np.array(arr, dtype=float)
    return dict(mean=arr.mean(), sd=arr.std(ddof=1), minimum=arr.min(),
                p05=np.percentile(arr, 5), median=np.median(arr),
                p95=np.percentile(arr, 95), maximum=arr.max())


def calibration(y, p, bins=10):
    # Input is already in full string key order. Keep ties in that order at boundaries.
    for i, ix in enumerate(np.array_split(np.argsort(p, kind="stable"), bins), 1):
        yield dict(bin=i, n=len(ix), positives=int(y[ix].sum()), mean_score=p[ix].mean(),
                   observed=y[ix].mean())


def negatives(y, za, p, ds, fold, w):
    out = {}
    for label, keep in (("reorder_only", (y == 0) & (za == 1)),
                        ("A_never", (y == 0) & (za == 0)), ("Z_positive", y == 1)):
        group_w = w[:, keep]
        n = group_w.sum(1)
        result = dict(mean_score=ratio(group_w @ p[keep], n),
                      positive_decision_rate=ratio(group_w @ (p[keep] >= THRESHOLD).astype(float), n))
        if label != "Z_positive":
            sub = keep | (y == 1)
            wins, pairs, _ = ranking(y[sub], p[sub], w[:, sub])
            result.update(auroc_vs_Z=ratio(wins, pairs),
                          within_vs_Z=within(y[sub], p[sub], ds[sub], fold[sub], w[:, sub])[0])
        out[label] = result
    return out


def summarize_predictions(work, out, *, save_draws=True):
    keys, ds, fold, y, za, pred = read_oof(work)
    w = weights(ds, fold, y)
    by_method, paired = bootstrap(y, pred, ds, fold, w)
    require(len([r for r in paired if r["primary"]]) == 1, "single primary comparison")
    require(all(r["valid"] == REPS for r in paired if r["metric"] == "within"), "within intervals")
    export(out/"paired.csv", paired)
    points, estimates, shuffles, shuffle_summary = [], [], [], []
    for method, scores in by_method.items():
        for d, measures in scores.items():
            m = ds == d if d in DATASETS else np.ones(len(ds), bool)
            point = dict(method=method, dataset=d, n=int(m.sum()), positives=int(y[m].sum()),
                         negatives=int((1-y[m]).sum()))
            if d != "macro":
                point.update(invalid_groups=sum(len(np.unique(y[m & (ds == dataset) & (fold == f)])) < 2
                                                for dataset in np.unique(ds[m]) for f in range(5)))
            point.update({k: v[0] for k, v in measures.items()})
            points.append(point)
            if method.startswith("E4-shuffle-"):
                shuffles.append(dict(seed=int(method.split("-")[-1]), **point))
            for metric, values in measures.items():
                estimates.append(dict(method=method, dataset=d, metric=metric, **interval(values)))
                if method == "shuffle_mean":
                    spread = descriptive([by_method[f"E4-shuffle-{seed}"][d][metric][0] for seed in SEEDS])
                    shuffle_summary.append(dict(dataset=d, metric=metric, seeds=len(SEEDS), **spread))
    export(out/"metrics.csv", points)
    export(out/"metric_intervals.csv", estimates)
    export(out/"shuffle.csv", shuffles)
    export(out/"shuffle_summary.csv", shuffle_summary)
    bins, subsets = [], {}
    for method, p in pred.items():
        for d in SCOPE:
            m = ds == d if d != "all" else np.ones(len(ds), bool)
            bins.extend(dict(method=method, dataset=d, **r) for r in calibration(y[m], p[m]))
        subsets[method] = negatives(y, za, p, ds, fold, w)
    export(out/"calibration.csv", bins)
    subgroup = []
    for label, measures in subsets["E4"].items():
        n = {"Z_positive": 210, "A_never": 412, "reorder_only": 49}[label]
        for metric in measures:
            methods = {s: scores[label][metric] for s, scores in subsets.items()}
            methods["shuffle_mean"] = np.mean([methods[f"E4-shuffle-{s}"] for s in SEEDS], axis=0)
            for method, values in methods.items():
                name = "fpr" if label != "Z_positive" and metric == "positive_decision_rate" else metric
                subgroup.append(dict(method=method, group=label, n=n, metric=name, **interval(values)))
    export(out/"negative_groups.csv", subgroup)
    # This local copy is for independent verification of the resampling design.
    if save_draws:
        savez(work/"evaluation/draws.npz", keys=np.array(keys), multiplicities=w)
    return by_method


def design_tables(work, out):
    labels = read_csv(work/"audit/labels.csv")
    features = []
    for block, names in COLUMNS.items():
        sources = {"Q": "cached question CLS", "R": "BM25 scores", "R65": "legacy BM25 scores",
                   "C": "Lucene contents df", "D": "question-passage cosine",
                   "S": "lexical and inter-passage structure"}
        features.append(dict(block=block, dimension=len(names), source=sources[block],
                             dense_start=names[0], dense_end=names[-1],
                             groups=" ".join(g for g, spec in GROUPS.items() if block in spec)))
    export(out/"features.csv", features)
    export(out/"feature_columns.csv", (dict(block=block, index=i, column=name)
                                       for block, names in COLUMNS.items() for i, name in enumerate(names)))
    rows, seen = [], []
    for f in range(5):
        for d in SCOPE:
            pool = [r for r in labels if d == "all" or r["dataset"] == d]
            candidates = [r for r in pool if int(r["fold"]) != f]
            outer = [r for r in pool if int(r["fold"]) == f]
            train = [r for r in candidates if r["closed"] == "0"]
            val = [r for r in outer if r["closed"] == "0"]
            n, pos = len(val), sum(int(r["z"]) for r in val)
            counts = Counter((r["dataset"], r["z"]) for r in val)
            pairs = sum(counts[group, "1"]*counts[group, "0"] for group in DATASETS)
            require(n and all(r["batch"] == "original" for r in outer) and
                    not set(map(key, train)).intersection(map(key, val)), "leakage")
            if d == "all":
                require(len(outer) == 200 and len(candidates) == 1800 and len(train) == 1285-n, "fold")
                seen.extend(map(key, val))
            else:
                require(len(outer) == 40, "outer dataset")
            rows.append(dict(fold=f, dataset=d, candidates=len(candidates), train=len(train),
                             train_original=sum(r["batch"] == "original" for r in train),
                             train_added=sum(r["batch"] == "added" for r in train),
                             train_positive=sum(int(r["z"]) for r in train), outer_pool=len(outer),
                             outer=n, positives=pos, negatives=n-pos, prevalence=pos/n, pairs=pairs,
                             valid_pair_group=int(pairs > 0)))
    require(len(seen) == len(set(seen)) == 671, "OOF unique")
    export(out/"folds.csv", rows)
    exports = read_csv(work/"fit/fits.csv")
    require(len(exports) == 145 and all(x["converged"] in ("1", "") for x in exports), "fit records")
    export(out/"convergence.csv", exports)


def run(work, out):
    root = work/"evaluation"
    lock = root/"complete.json"
    code = implementation("stats.py", "evaluate.py", "config.py")
    if lock.is_file():
        obj = sealed(lock)
        require(obj["implementation"] == code and obj["oof"] == sha(work/"fit/oof.csv"), "evaluation version")
        check_files(out, obj["artifacts"])
        check_files(root, obj["local"])
        return
    start = stamp()
    design_tables(work, out)
    by_method = summarize_predictions(work, out)
    names = ("features", "feature_columns", "folds", "convergence", "metrics", "paired", "metric_intervals",
             "shuffle", "shuffle_summary", "calibration", "negative_groups")
    artifacts = inventory(out, [out/(name+".csv") for name in names])
    seal(lock, dict(start=start, end=stamp(), oof=sha(work/"fit/oof.csv"), implementation=code,
                    local=inventory(root, [root/"draws.npz"]), artifacts=artifacts))
    print("OOF", len(by_method)-1, "methods/seeds")
    for row in read_csv(out/"paired.csv"):
        if row["metric"] == "within" and row["dataset"] == "all":
            print(row["left"], "-", row["right"], row["value"], row["low"], row["high"])


if __name__ == "__main__":
    run(*roots(sys.argv[1]))
