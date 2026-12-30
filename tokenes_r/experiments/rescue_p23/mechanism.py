"""Post-fit order diagnostics, restricted to eligible held-out original questions."""
from collections import defaultdict
import sys

import numpy as np

from ..task2_rescue.common import POS, require
from ..task2_rescue.evaluate import export
from ..task2_rescue.stats import interval, ranking, ratio, within
from .common import (METHODS, SCOPE, SEEDS, SLOTS, Stage, load_a, mask, paths,
                     read_npz, validated)
from .model import AUX, ORDER


def order_wins(y, t):
    """Pair-weighted within question and budget. A tie is half a win."""
    pair = (y[:, :, None] == 1) & (y[:, None, :] == 0)
    win = (t[:, :, None] > t[:, None, :]) + .5*(t[:, :, None] == t[:, None, :])
    pairs = pair.sum((1, 2))
    return (win*pair).sum((1, 2))/np.maximum(pairs, 1), pairs


def group_analysis(rows, ya, yb, z, ds, fold, w, predictions):
    base = ya.max((1, 2))
    for universe, any_order in (("A", base), ("A+B", np.maximum(base, yb.max((1, 2))))):
        groups = {"original": z == 1, "other": (z == 0) & (any_order == 1), "never": any_order == 0}
        require(np.all(sum(groups.values()) == 1), "rescue partition")
        for d in SCOPE:
            dataset = mask(ds, d)
            for m in METHODS:
                ps = [r[m] for r in predictions]
                for name, group in groups.items():
                    keep = group & dataset
                    ww = w[:, keep].astype(float)
                    meta = dict(universe=universe, dataset=d, method=m, higher=name, lower="none",
                                n_high=keep.sum(), n_low=0, n_pairs=0)
                    for metric, values in (("mean_r", ps), ("above_half", [p >= .5 for p in ps])):
                        result = np.mean([ratio(ww @ v[keep], ww.sum(1)) for v in values], 0)
                        rows.append(dict(**meta, metric=metric, **interval(result)))
                for high, low in (("original", "other"), ("original", "never"), ("other", "never")):
                    keep = (groups[high] | groups[low]) & dataset
                    target = groups[high][keep].astype(int)
                    pool, same = [], []
                    for p in ps:
                        wins, den, _ = ranking(target, p[keep], w[:, keep])
                        pool.append(ratio(wins, den))
                        score, pairs = within(target, p[keep], ds[keep], fold[keep], w[:, keep])
                        same.append(score)
                    for metric, vals in (("within", same), ("auroc", pool)):
                        rows.append(dict(universe=universe, dataset=d, method=m, higher=high, lower=low,
                                         n_high=target.sum(), n_low=len(target)-target.sum(),
                                         n_pairs=int(pairs[0] if metric == "within" else den[0]),
                                         metric=metric, **interval(np.mean(vals, axis=0))))


def aux_measures(y, p, t, w):
    n = y.shape[1]
    mean = y.mean(1)
    flip = (np.ptp(y, axis=1) > 0).astype(int)
    denom = w.sum(1)
    result = dict(pred_mean=ratio(w @ p, denom), observed_mean=ratio(w @ mean, denom),
                  mse=ratio(w @ ((mean-p)**2), denom), mae=ratio(w @ np.abs(mean-p), denom))
    if n > 1:
        risk = 1-p**n-(1-p)**n
        wins, total, ap = ranking(flip, risk, w)
        result.update(flip_auroc=ratio(wins, total), flip_ap=ap,
                      flip_brier=ratio(w @ ((risk-flip)**2), denom),
                      predicted_flip=ratio(w @ risk, denom))
    if t is not None and n > 1:
        score, pairs = order_wins(y, t)
        wins, total, _ = ranking(flip, np.ptp(t, 1), w)
        result.update(order_accuracy=ratio(w @ score, w @ (pairs > 0).astype(float)),
                      order_micro=ratio(w @ (score*pairs), w @ pairs.astype(float)),
                      spread_auroc=ratio(wins, total))
    return result


def order_analysis(rows, paired, ya, yb, ds, w, predictions):
    for tag, labels, ks, counts in (("B", yb, POS[2:], [4]*5), ("A", ya, POS, SLOTS)):
        for j, (k, size) in enumerate(zip(ks, counts)):
            for d in SCOPE:
                ix = mask(ds, d)
                y = labels[ix, j, :size]
                require(np.isin(y, [0, 1]).all(), "unknown slot")
                ww = w[:, ix]
                npos = y.sum(1)
                meta = dict(group=tag, k=k, dataset=d, n=int(ix.sum()), orders=size,
                            flips=int((np.ptp(y, axis=1) > 0).sum()),
                            pairs=int((npos*(size-npos)).sum()))
                by_method = {}
                for m in ("constant", *AUX):
                    results = defaultdict(list)
                    for pred in predictions:
                        p = pred["constant"][ix, POS.index(k)] if m == "constant" else pred[m+"_mean_"+tag][ix, j]
                        t = pred[m+"_order_"+tag][ix, j, :size] if m in ORDER else None
                        for name, values in aux_measures(y, p, t, ww).items():
                            results[name].append(values)
                    by_method[m] = {name: np.stack(values) for name, values in results.items()}
                    for name, values in by_method[m].items():
                        rows.append(dict(**meta, method=m, metric=name, **interval(values.mean(0))))
                for ref in ("constant", "M1", "M2", "M4", "M3-noRank"):
                    for name, other in by_method[ref].items():
                        if name in ("mse", "mae", "order_accuracy", "flip_auroc", "flip_brier", "spread_auroc"):
                            diff = (by_method["M3"][name]-other).mean(0)
                            paired.append(dict(**meta, left="M3", right=ref, metric=name, **interval(diff)))
            print("order analysis", tag, k, flush=True)


def summarize(root, part):
    seeds = SEEDS[:1] if part == "first" else SEEDS
    deps = {"input": validated(root, "input")}
    deps.update({str(s): validated(root, f"oof/{s}") for s in seeds})
    stage = Stage(root, f"stats/{part}/mechanism", ["mechanism", "model"], deps)
    if stage.cached:
        return
    out = stage.lock.parent
    a = load_a(root)
    boot = read_npz(root/"input/draws.npz")
    ix, w = boot["ix"], boot["w2"]
    ds, fold, z = a["keys"][ix, 0], a["fold"][ix], a["z"][ix]
    ya, yb = a["ya"][ix], read_npz(root/"input/diagnostic.npz", ["yb"])["yb"][ix]

    def subset(name):
        return [{m: p[ix] for m, p in read_npz(root/f"oof/{s}/{name}.npz").items()} for s in seeds]

    groups, orders, differences = [], [], []
    group_analysis(groups, ya, yb, z, ds, fold, w, subset("r"))
    order_analysis(orders, differences, ya, yb, ds, w, subset("aux"))
    files = []
    for name, rows in (("rescue_groups", groups), ("mechanism", orders), ("mechanism_paired", differences)):
        export(out/f"{name}.csv", rows)
        files.append(out/f"{name}.csv")
    stage.finish(files)


if __name__ == "__main__":
    summarize(paths(sys.argv[1])[0], sys.argv[2])
