"""Paired question bootstrap. Row zero always contains the observed sample."""
from collections import defaultdict

import numpy as np

from .common import DATASETS, REPS, SEED, require
from .config import THRESHOLD, CONTRASTS


def weights(*strata, reps=REPS, seed=SEED):
    """Frequency representation of an ordinary stratified bootstrap, with shared draws."""
    groups = defaultdict(list)
    for i, group in enumerate(zip(*strata, strict=True)):
        groups[group].append(i)
    rng = np.random.default_rng(seed)
    result = np.ones((reps+1, len(strata[0])), dtype=np.int16)
    for g in sorted(groups):
        ix = groups[g]
        n = len(ix)
        draws = rng.integers(0, n, size=(reps, n))
        counts = np.bincount((draws + np.arange(reps)[:, None]*n).ravel(), minlength=reps*n)
        result[1:, ix] = counts.reshape(reps, n)
    require((result.sum(axis=1) == result.shape[1]).all(), "bootstrap denominators")
    return result


def ratio(num, den, default=np.nan):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)),
                                           default, dtype=float), where=np.asarray(den) != 0)


def interval(a):
    valid = np.isfinite(a[1:])
    lo, hi = np.percentile(a[1:][valid], [2.5, 97.5]) if valid.any() else (np.nan, np.nan)
    return dict(value=float(a[0]), low=float(lo), high=float(hi), valid=int(valid.sum()),
                invalid=int((~valid).sum()))


def ranking(y, p, w):
    """AUROC concordant pairs and AP from cumulative counts at distinct thresholds."""
    order = np.argsort(-p, kind="stable")
    starts = np.flatnonzero(np.r_[True, p[order][1:] != p[order][:-1]])
    pos = np.add.reduceat(w[:, order]*y[order], starts, axis=1, dtype=np.int32)
    neg = np.add.reduceat(w[:, order]*(1-y[order]), starts, axis=1, dtype=np.int32)
    tp = np.cumsum(pos, axis=1, dtype=np.int32)
    fp = np.cumsum(neg, axis=1, dtype=np.int32)
    pairs = tp[:, -1]*fp[:, -1]
    wins = (neg*(tp - .5*pos)).sum(axis=1)
    ap = ratio((pos*ratio(tp, tp+fp, 0)).sum(axis=1), tp[:, -1])
    ap[pairs == 0] = np.nan
    return wins, pairs, ap


def within(y, p, ds, fold, w):
    """Never compare scores across datasets or fitted models (outer folds)."""
    won, pairs = np.zeros((2, len(w)))
    for d, f in sorted(set(zip(ds, fold))):
        m = (ds == d) & (fold == f)
        if len(np.unique(y[m])) < 2:
            continue
        a, b, _ = ranking(y[m], p[m], w[:, m])
        won += a
        pairs += b
    return ratio(won, pairs), pairs


def metrics(y, p, ds, fold, w):
    require(len(y) == len(p) == w.shape[1] and np.isin(y, [0, 1]).all() and
            np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "prediction arrays")
    wins, pairs, ap = ranking(y, p, w)
    auc, effective = within(y, p, ds, fold, w)
    selected = p >= THRESHOLD
    tp, fp, tn, fn = (w[:, mask].sum(1) for mask in
                      ((y == 1) & selected, (y == 0) & selected, (y == 0) & ~selected, (y == 1) & ~selected))
    n = w.sum(1)
    prevalence = ratio(tp+fn, n)
    return dict(within=auc, pairs=effective, auroc=ratio(wins, pairs), ap=ap, prevalence=prevalence,
                ap_gain=ap-prevalence, brier=ratio(w @ ((p-y)**2), n), tp=tp, fp=fp, tn=tn, fn=fn,
                precision=ratio(tp, tp+fp, 0.), recall=ratio(tp, tp+fn, 0.),
                f1=ratio(2*tp, 2*tp+fp+fn, 0.), no_predicted_positive=(tp+fp == 0).astype(float))


def all_metrics(y, p, ds, fold, w):
    result = {}
    for d in ("all", *DATASETS):
        m = ds == d if d != "all" else np.ones(len(y), bool)
        result[d] = metrics(y[m], p[m], ds[m], fold[m], w[:, m])
    result["macro"] = {"within": np.mean([result[d]["within"] for d in DATASETS], axis=0)}
    return result


def bootstrap(y, predictions, ds, fold, w):
    by_method = {method: all_metrics(y, p, ds, fold, w) for method, p in predictions.items()}
    shuffles = [name for name in predictions if name.startswith("E4-shuffle-")]
    require(len(shuffles) == 20, "20 shuffle seeds")
    by_method["shuffle_mean"] = {
        d: {m: np.mean([by_method[s][d][m] for s in shuffles], axis=0) for m in scores}
        for d, scores in by_method["E4"].items()}
    for ref in ["identity", "constant"]:
        for scores in by_method[ref].values():
            require(np.allclose(scores["within"], .5), "tied reference")
    paired = []
    for a, b in CONTRASTS:
        for d in by_method[a]:
            for m in ("within", "auroc", "ap", "ap_gain", "brier", "precision", "recall", "f1"):
                if m not in by_method[a][d]:
                    continue
                delta = by_method[a][d][m] - by_method[b][d][m]
                primary = (a, b) == CONTRASTS[0] and d == "all" and m == "within"
                paired.append(dict(left=a, right=b, dataset=d, metric=m, primary=int(primary),
                                   **interval(delta)))
    return by_method, paired
