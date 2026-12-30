"""Independent OOF analysis using explicit pairs and independent resampling.

No call to the training metrics or bootstrap functions. Check the full 2,000 draws of
the primary estimand, secondary contrasts, pooled and per-dataset metrics.
"""
import csv
from collections import defaultdict
import sys

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from .common import (DATASETS, REPS, SEED, SEEDS, key, require, roots, same_keys, sealed,
                     unique, verify)
from .config import CONTRASTS, THRESHOLD


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_close(value, target, label, tol=1e-11):
    if np.isnan(value):
        require(str(target) == "NA" or (not isinstance(target, str) and np.isnan(target)), label)
        return 0.
    error = abs(float(value)-float(target))
    require(error <= tol, f"{label}: absolute error {error}")
    return error


def recompute_intervals(values, row, label, errors):
    finite = values[1:][np.isfinite(values[1:])]
    require(len(finite) == int(row["valid"]) and REPS-len(finite) == int(row["invalid"]), label)
    lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    for field, estimate in zip(("value", "low", "high"), (values[0], lo, hi)):
        errors.append(check_close(estimate, row[field], f"{label}/{field}"))


def draw_counts(ds, fold, y):
    """Draw actual row numbers anew, then count occurrences."""
    cells = defaultdict(list)
    for i in range(len(ds)):
        cells[str(ds[i]), int(fold[i]), int(y[i])].append(i)
    rng = np.random.default_rng(SEED)
    samples = np.concatenate([rng.choice(cells[k], (REPS, len(cells[k])), replace=True)
                              for k in sorted(cells)], axis=1)
    counts = np.ones((REPS+1, len(ds)), dtype=np.int64)
    counts[1:] = np.stack([np.bincount(draw, minlength=len(ds)) for draw in samples])
    return counts


def explicit_pairs(ds, fold, y, pred, counts, subset=None):
    """Construct all positive-negative pairs independently of the rank-sum implementation."""
    valid = np.ones(len(ds), dtype=bool) if subset is None else subset
    pairs = [(i, j) for i in np.flatnonzero(valid & (y == 1))
             for j in np.flatnonzero(valid & (y == 0)) if ds[i] == ds[j] and fold[i] == fold[j]]
    left, right = np.asarray(pairs).T
    scores = np.stack(list(pred.values()))
    difference = scores[:, left]-scores[:, right]
    credit = (np.sign(difference)+1)/2
    results, pair_counts = {}, {}
    for d in DATASETS:
        g = ds[left] == d
        if not g.any() and subset is not None:
            continue
        w = counts[:, left[g]] * counts[:, right[g]]
        pair_counts[d] = w.sum(1)
        results[d] = w.astype(float) @ credit[:, g].T
    pair_counts["all"] = sum(pair_counts.values())
    results["all"] = sum(results.values())
    with np.errstate(invalid="ignore"):
        auc = {d: a/pair_counts[d][:, None] for d, a in results.items()}
    if subset is None:
        auc["macro"] = sum(auc[d] for d in DATASETS)/len(DATASETS)
    return auc, pair_counts


def sklearn_points(y, p):
    labels = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(y, labels, average="binary", zero_division=0)
    ap = average_precision_score(y, p)
    return dict(ap=ap, auroc=roc_auc_score(y, p), prevalence=y.mean(), ap_gain=ap-y.mean(),
                brier=brier_score_loss(y, p), tp=tp, tn=tn, fp=fp, fn=fn,
                no_predicted_positive=float(tp+fp == 0), precision=precision, recall=recall, f1=f1)


def recompute_draws(y, p, counts):
    """Use an ascending score histogram and reverse-threshold precision for AP."""
    _, inverse = np.unique(p, return_inverse=True)
    bins = int(inverse.max())+1
    true = np.flatnonzero(y)
    false = np.flatnonzero(1-y)
    def collapse(ix):
        out = np.zeros((counts.shape[0], bins), dtype=np.int32)
        if bins == len(y):
            out[:, inverse[ix]] = counts[:, ix]
        else:
            for i in ix:
                out[:, inverse[i]] += counts[:, i]
        return out

    pos, neg = collapse(true), collapse(false)
    n1, n0 = pos.sum(1), neg.sum(1)
    neg_before = np.cumsum(neg, axis=1, dtype=np.int32)-neg
    pos_at = n1[:, None]-np.cumsum(pos, axis=1, dtype=np.int32)+pos
    neg_at = n0[:, None]-neg_before
    ap = (pos*(pos_at/np.maximum(pos_at+neg_at, 1))).sum(1)/n1
    auroc = (pos*(neg_before+.5*neg)).sum(1)/(n1*n0)
    tp = counts[:, true[p[true] >= THRESHOLD]].sum(1)
    fp = counts[:, false[p[false] >= THRESHOLD]].sum(1)
    fn = n1-tp
    return dict(auroc=auroc, ap=ap, prevalence=n1/(n1+n0), ap_gain=ap-n1/(n1+n0),
                brier=(counts*((y-p)**2)).sum(1)/(n1+n0),
                tp=tp, tn=n0-fp, fp=fp, fn=fn, no_predicted_positive=(tp+fp == 0).astype(float),
                precision=tp/np.maximum(1, tp+fp), recall=tp/n1, f1=2*tp/(2*tp+fp+fn))


def input_data(work):
    locked = sealed(work/"evaluation/complete.json")
    verify(work/"fit/oof.csv", locked["oof"])
    labels = unique(r for r in read_csv(work/"audit/labels.csv") if r["batch"] == "original"
                    and r["closed"] == "0")
    keys = sorted(labels)
    y = np.array([int(labels[k]["z"]) for k in keys])
    a = np.array([int(labels[k]["z_a"]) for k in keys])
    ds = np.array([k[0] for k in keys])
    fold = np.array([int(labels[k]["fold"]) for k in keys])
    methods = defaultdict(dict)
    for row in read_csv(work/"fit/oof.csv"):
        method = row["method"]+("-"+row["seed"] if row["method"] == "E4-shuffle" else "")
        q = key(row)
        require(q in labels and q not in methods[method] and row["batch"] == "original"
                and row["z"] == labels[q]["z"] and row["fold"] == labels[q]["fold"], "OOF key")
        methods[method][q] = float(row["p"])
    require(len(methods) == 29 and all(len(x) == 671 for x in methods.values()), "prediction coverage")
    pred = {name: np.array([values[q] for q in keys]) for name, values in methods.items()}
    counts = draw_counts(ds, fold, y)
    with np.load(work/"evaluation/draws.npz") as data:
        require(np.array_equal(data["keys"], keys) and np.array_equal(data["multiplicities"], counts),
                "independent resampling")
    return ds, fold, y, a, pred, counts


def verify_all(work, out):
    ds, fold, y, a, pred, counts = input_data(work)
    auc, pairs = explicit_pairs(ds, fold, y, pred, counts)
    require((pairs["all"] == 3476).all(), "within denominator")
    points = unique(read_csv(out/"metrics.csv"), lambda r: (r["dataset"], r["method"]))
    ci = unique(read_csv(out/"metric_intervals.csv"), lambda r: (r["dataset"], r["method"], r["metric"]))
    diffs = unique(read_csv(out/"paired.csv"),
                   lambda r: (r["dataset"], r["left"], r["right"], r["metric"]))
    require(sum(int(r["primary"]) for r in diffs.values()) == 1
            and diffs["all", "E4", "E0", "within"]["primary"] == "1", "primary")
    errors, comparisons = [], []
    for d in ("all", *DATASETS, "macro"):
        group = ds == d if d in DATASETS else np.ones(len(y), dtype=bool)
        current = {}
        for i, (method, p) in enumerate(pred.items()):
            values = {"within": auc[d][:, i]}
            if d != "macro":
                values["pairs"] = pairs[d]
                values.update(recompute_draws(y[group], p[group], counts[:, group]))
                for name, point in sklearn_points(y[group], p[group]).items():
                    errors.append(check_close(point, values[name][0], f"sklearn {method} {d} {name}"))
            current[method] = values
        current["shuffle_mean"] = {k: np.mean([current[f"E4-shuffle-{s}"][k] for s in SEEDS], axis=0)
                                   for k in current["E4"]}
        for method, measures in current.items():
            row = points[d, method]
            require(int(row["n"]) == group.sum() and int(row["positives"]) == y[group].sum(), "metrics n")
            for name, arr in measures.items():
                errors.append(check_close(arr[0], row[name], f"{method} {d} {name}"))
                recompute_intervals(arr, ci[d, method, name], f"{d} {method} {name}", errors)
        for left, right in CONTRASTS:
            for name in (["within"] if d == "macro" else
                         ["within", "auroc", "ap", "ap_gain", "brier", "precision", "recall", "f1"]):
                delta = current[left][name]-current[right][name]
                path = d, left, right, name
                comparisons.append(path)
                recompute_intervals(delta, diffs[path], str(path), errors)
    same_keys(comparisons, diffs, "paired contrasts")
    negatives = unique(read_csv(out/"negative_groups.csv"), lambda r: (r["group"], r["method"], r["metric"]))
    reviewed = []
    for name, mask in (("reorder_only", (y == 0) & (a == 1)), ("A_never", a == 0), ("Z_positive", y == 1)):
        ix = mask | (y == 1)
        negative = name != "Z_positive"
        if negative:
            sub, _ = explicit_pairs(ds, fold, y, pred, counts, ix)
        data, total = {}, counts[:, mask].sum(axis=1)
        for i, (method, p) in enumerate(pred.items()):
            with np.errstate(invalid="ignore"):
                values = {"mean_score": (p[mask]*counts[:, mask]).sum(1)/total,
                          "fpr" if negative else "positive_decision_rate":
                          counts[:, mask & (p >= THRESHOLD)].sum(1)/total}
                if negative:
                    values.update(auroc_vs_Z=recompute_draws(y[ix], p[ix], counts[:, ix])["auroc"],
                                  within_vs_Z=sub["all"][:, i])
                    errors.append(check_close(roc_auc_score(y[ix], p[ix]), values["auroc_vs_Z"][0], name))
            data[method] = values
        data["shuffle_mean"] = {k: np.mean([data[f"E4-shuffle-{s}"][k] for s in SEEDS], axis=0)
                                for k in data["E4"]}
        for method, values in data.items():
            for metric, samples in values.items():
                keypath = name, method, metric
                reviewed.append(keypath)
                row = negatives[keypath]
                require(int(row["n"]) == mask.sum(), "negative group size")
                recompute_intervals(samples, row, str(keypath), errors)
    same_keys(reviewed, negatives, "subgroup intervals")
    spread = read_csv(out/"shuffle_summary.csv")
    for row in spread:
        d, metric = row["dataset"], row["metric"]
        v = np.array([float(points[d, f"E4-shuffle-{s}"][metric]) for s in SEEDS])
        require(int(row["seeds"]) == len(v), "seed count")
        summary = dict(mean=sum(v)/len(v), sd=np.sqrt(sum((v-v.mean())**2)/(len(v)-1)),
                       minimum=min(v), maximum=max(v), median=np.median(v),
                       p05=np.quantile(v, .05), p95=np.quantile(v, .95))
        for k, value in summary.items():
            errors.append(check_close(value, row[k], f"seed distribution/{k}"))
    print("Independent metrics+intervals", len(ci), "paired", len(diffs),
          "checks", len(errors), "max error", max(errors))
    return dict(OOF_methods=len(pred), bootstrap_draws=len(counts)-1, pairs=pairs["all"][0],
                metric_intervals=len(ci), paired_intervals=len(diffs), subgroup_intervals=len(reviewed),
                shuffle_distributions=len(spread), value_checks=len(errors),
                max_metric_error=max(errors))


if __name__ == "__main__":
    verify_all(*roots(sys.argv[1]))
