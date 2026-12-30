"""P2 and supplementary LR results with P1's exact resampling frequencies."""
import sys

import numpy as np

from ..task2_rescue.common import POS, require
from ..task2_rescue.evaluate import export, read_csv
from ..task2_rescue.stats import all_metrics, interval, ratio
from .common import (METHODS, N, SEEDS, SCOPE, Stage, load_a, mask, paths, read_npz, validated)

P2_DIFF = [("M3", rhs) for rhs in ("M2", "M0", "M1", "M4", "M3-noRank", "Q-only")]
P2_DIFF += [("M3-noRank", "M2"), ("M0", "Q-only")]
LR_DIFF = [("QD", "E0"), ("QD", "E1"), ("E3", "QD"), ("E3", "E1"), ("E3", "D-shuffle")]


def compare(out, prefix, scores, ds, fold, y, w, contrasts):
    methods = {}
    seed_rows, rows, intervals, pairs = [], [], [], []
    for name, variants in scores.items():
        metrics = [all_metrics(y, p, ds, fold, w) for p in variants.values()]
        methods[name] = {}
        for d in (*SCOPE, "macro"):
            group = mask(ds, "all" if d == "macro" else d)
            meta = dict(method=name, dataset=d, n=group.sum(), positives=y[group].sum())
            for seed, results in zip(variants, metrics):
                seed_rows.append(dict(**meta, seed=seed, **{k: v[0] for k, v in results[d].items()}))
            draws = {}
            for key in metrics[0][d]:
                values = np.stack([m[d][key] for m in metrics])
                draws[key] = values
                estimate = interval(values.mean(0))
                intervals.append(dict(**meta, metric=key,
                                      sd=values[:, 0].std(ddof=1) if len(values) > 1 else None,
                                      **estimate))
            methods[name][d] = draws
            rows.append(dict(**meta, **{k: v[:, 0].mean() for k, v in draws.items()}))
        require((methods[name]["all"]["pairs"] == 3476).all(), "valid question pairs")
    for left, right in contrasts:
        for d, scores_by_key in methods[left].items():
            for key, values in scores_by_key.items():
                if key in ("prevalence", "pairs", "no_predicted_positive"):
                    continue
                delta = values-methods[right][d][key]
                primary = prefix == "p2" and (left, right, d, key) == ("M3", "M2", "all", "within")
                pairs.append(dict(left=left, right=right, dataset=d, metric=key,
                                  primary=int(primary), **interval(delta.mean(0))))
    files = []
    for suffix, data in (("seeds", seed_rows), ("metrics", rows), ("intervals", intervals), ("paired", pairs)):
        path = out/f"{prefix}_{suffix}.csv"
        export(path, data)
        files.append(path)
    print(prefix, [(r["method"], round(r["within"], 5)) for r in rows if r["dataset"] == "all"])
    print("within differences", [r for r in pairs if r["dataset"] == "all" and r["metric"] == "within"])
    return files


def intersections(ya, yb, w, ds, closed):
    """A flip or B flip is a subset of an eight-order flip. The converse can fail."""
    rows = []
    for j, k in enumerate(POS[2:]):
        a = ya[:, j+2]
        b = yb[:, j]
        fa, fb = np.ptp(a, axis=1) > 0, np.ptp(b, axis=1) > 0
        both = np.ptp(np.column_stack((a, b)), axis=1) > 0
        for scope in ("all", "wrong"):
            for d in SCOPE:
                keep = mask(ds, d) & ((closed == 0) if scope == "wrong" else True)
                weights = w[:, keep].astype(float)
                cells = np.column_stack((~fa & ~fb, ~fa & fb, fa & ~fb, fa & fb, both))
                n00, n01, n10, n11, n8 = (weights @ cells[keep]).T
                na, nb, union = n10+n11, n01+n11, n01+n10+n11
                n = weights.sum(1)
                require(np.all(n == union+n00) and (n8 >= union).all(), "intersection")
                stats = dict(A=ratio(na, n), B=ratio(nb, n), both=ratio(n11, n), either=ratio(union, n),
                             jaccard=ratio(n11, union), B_given_A=ratio(n11, na),
                             B_given_no_A=ratio(n01, n-na), A_given_B=ratio(n11, nb),
                             A_given_no_B=ratio(n10, n-nb), eight=ratio(n8, n))
                for x, y in (("A", "B"), ("B", "A")):
                    stats[f"{x}_risk_diff"] = stats[f"{x}_given_{y}"]-stats[f"{x}_given_no_{y}"]
                for name, values in stats.items():
                    rows.append(dict(scope=scope, dataset=d, k=k, n=int(n[0]), n00=int(n00[0]),
                                     n01=int(n01[0]), n10=int(n10[0]), n11=int(n11[0]),
                                     union=int(union[0]), eight=int(n8[0]),
                                     opposite_constants=int(n8[0]-union[0]), metric=name,
                                     **interval(values)))
    return rows


def summarize(root, part):
    control = part == "control"
    seeds = SEEDS[:1] if part == "first" else SEEDS
    deps = {"input": validated(root, "input")}
    if control:
        deps["control"] = validated(root, "control")
    else:
        deps.update({s: validated(root, f"oof/{s}") for s in map(str, seeds)})
    stage = Stage(root, f"stats/{part}/classification", ["classification"], deps)
    if stage.cached:
        return
    out = stage.lock.parent
    data = load_a(root)
    boot = read_npz(root/"input/draws.npz")
    ix, w = boot["ix"], boot["w2"]
    ds, fold, y = data["keys"][ix, 0], data["fold"][ix], data["z"][ix]
    require((len(y), y.sum(), w.shape) == (671, 210, (2001, 671)), "P2 pool")
    extras = []
    if control:
        p = read_npz(root/"control/oof.npz")
        require(np.array_equal(ix, p.pop("ix")), "P1 ordering")
        scores = {m: {42: p[m]} for m in ("E0", "E1", "QD", "E3")}
        scores["D-shuffle"] = {s: p[f"D-shuffle-{s}"] for s in range(42, 62)}
        b = read_npz(root/"input/diagnostic.npz", ["yb"])
        cells = intersections(data["ya"][:N], b["yb"], boot["w3"],
                              data["keys"][:N, 0], data["closed"][:N])
        extras.append(out/"flip_intersections.csv")
        export(extras[-1], cells)
        prefix, diff = "lr", LR_DIFF
    else:
        pred = {s: read_npz(root/f"oof/{s}/r.npz") for s in seeds}
        scores = {m: {s: pred[s][m][ix] for s in seeds} for m in METHODS}
        extras.append(out/"training.csv")
        export(extras[-1], [r for s in seeds for r in read_csv(root/f"oof/{s}/train.csv")])
        prefix, diff = "p2", P2_DIFF
    files = compare(out, prefix, scores, ds, fold, y, w, diff)
    stage.finish(files+extras)


if __name__ == "__main__":
    summarize(paths(sys.argv[1])[0], sys.argv[2])
