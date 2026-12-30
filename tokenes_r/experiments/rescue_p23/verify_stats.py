"""Recompute estimates without invoking the analysis, allocation or statistics modules."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from ..task2_rescue.common import require
from ..task2_rescue.evaluate import read_csv
from .common import BUDGETS, METHODS, N, SCOPE, read_npz


def independent_weights(*columns):
    groups = list(zip(*columns, strict=True))
    rng = np.random.default_rng(42)
    counts = np.zeros((2000, len(groups)), dtype=np.int32)
    for g in sorted(set(groups)):
        members = np.array([i for i, key in enumerate(groups) if key == g])
        draws = rng.choice(members, size=(2000, len(members)), replace=True)
        np.add.at(counts, (np.arange(2000)[:, None], draws), 1)
    return np.vstack((np.ones((1, len(groups)), np.int32), counts))


def check_ci(name, x, row, checks):
    lo, hi = np.quantile(x[1:], [.025, .975])
    checks.close(name, [float(row[k]) for k in ("value", "low", "high")], [x[0], lo, hi])
    require(int(row["valid"]) == 2000 and int(row["invalid"]) == 0, "bootstrap count")


def compare_p2(root, part, seeds, a, boot, checks):
    ix, w = boot["ix"], boot["w2"]
    ds, fold, y = a["keys"][ix, 0], a["fold"][ix], a["z"][ix]
    checks.close("P2 bootstrap indices", independent_weights(ds, fold, y), w, 0)
    preds = {s: read_npz(root/f"oof/{s}/r.npz") for s in seeds}
    scoped = {}
    for d in SCOPE:
        keep = np.ones(len(y), bool) if d == "all" else ds == d
        pos, neg = np.where((ds[:, None] == ds) & (fold[:, None] == fold) &
                            ((keep & (y == 1))[:, None]) & (y == 0))
        weights = (w[:, pos]*w[:, neg]).astype(np.float64)
        require(len(pos) == (3476 if d == "all" else len(pos)) and (weights.sum(1) == len(pos)).all(),
                "paired denominator")
        scoped[d] = (keep, pos, neg, weights)
    for mode in ("p2", "lr"):
        if mode == "p2":
            folder = root/f"stats/{part}/classification"
            score = {m: {s: preds[s][m][ix] for s in seeds} for m in METHODS}
        else:
            folder = root/"stats/control/classification"
            control = read_npz(root/"control/oof.npz")
            score = {m: {42: control[m]} for m in ["E0", "E1", "QD", "E3"]}
            score["D-shuffle"] = {s: control[f"D-shuffle-{s}"] for s in range(42, 62)}
        records = read_csv(folder/f"{mode}_seeds.csv")
        points = {(r["dataset"], r["method"], int(r["seed"])): r for r in records}
        estimates = {}
        for m, variants in score.items():
            for d, (keep, pos, neg, weights) in scoped.items():
                results = []
                for seed, p in variants.items():
                    row = points[d, m, seed]
                    pair = (p[pos] > p[neg])+.5*(p[pos] == p[neg])
                    results.append((weights @ pair)/len(pos))
                    truth, prob, binary = y[keep], p[keep], p[keep] >= .5
                    tn, fp, fn, tp = confusion_matrix(truth, binary).ravel()
                    ref = dict(auroc=roc_auc_score(truth, prob), ap=average_precision_score(truth, prob),
                               brier=brier_score_loss(truth, prob), within=pair.mean(), pairs=len(pos),
                               precision=precision_score(truth, binary, zero_division=0),
                               recall=recall_score(truth, binary), f1=f1_score(truth, binary),
                               tn=tn, fp=fp, fn=fn, tp=tp)
                    checks.close("sklearn and pair-count metrics", [float(row[k]) for k in ref],
                                 list(ref.values()))
                estimates[m, d] = np.stack(results)
            estimates[m, "macro"] = np.mean([estimates[m, d] for d in SCOPE[1:]], 0)
        for r in read_csv(folder/f"{mode}_paired.csv"):
            if r["metric"] == "within":
                diff = estimates[r["left"], r["dataset"]]-estimates[r["right"], r["dataset"]]
                check_ci(mode+" within paired interval", diff.mean(0), r, checks)


def independent_match(input_by_policy, y_by_policy, target):
    """Sort policies by cost and linearly interpolate each sample separately."""
    order = np.argsort(input_by_policy, axis=1, kind="stable")
    x = np.take_along_axis(input_by_policy, order, axis=1)
    y = np.take_along_axis(y_by_policy, order, axis=1)
    result = np.zeros_like(target, float)
    for i in range(len(x)):
        # First scanned policy wins exact ties, including cost ties in resamples.
        keep = np.r_[True, np.diff(x[i]) > 1e-8]
        result[i] = np.interp(target[i], x[i, keep], y[i, keep])
    return result


def decision_checks(root, seed, checks):
    fixed = read_npz(root/"fixed/predictions.npz")
    r = read_npz(root/f"oof/{seed}/r.npz")
    chosen = read_npz(root/f"route/{seed}/decisions.npz")
    saved = read_npz(root/f"route/{seed}/gain.npz")
    for name in (*METHODS, "Dataset", "Train-hull"):
        if name in METHODS:
            k = "query" if name == "Q-only" else "full"
            c = fixed[k+"_c"]
            p = c*(1-fixed[k+"_b"])+(1-c)*fixed[k+"_a"]*r[name][:, None]
            gain = np.column_stack((c, p))-c
            checks.close("G from absolute expected accuracy", saved[name], gain)
            t = fixed["delta"]
        else:
            k = "dataset" if name == "Dataset" else "global"
            gain, t = fixed[k+"_acc"], fixed[k+"_delta"]
        best = [np.argmax(1000*gain-lam*t, 1) for lam in np.r_[0, 10**np.linspace(-5, 1, 241)]]
        checks.close("all lambda decisions", chosen[name], best, 0)
    return chosen


def compare_p3(root, part, seeds, data, boot, checks):
    folder = root/f"stats/{part}/routing"
    y, cost, output = data["acc"], data["inp"], data["out"]
    ds, fold = data["keys"][:, 0], data["fold"]
    w = independent_weights(ds, fold)
    checks.close("P3 bootstrap indices", boot["w3"], w, 0)
    metrics = read_csv(folder/"p3_seeds.csv")
    methods = list(dict.fromkeys(row["method"] for row in metrics))
    rows = {(int(row["seed"]), row["method"], row["dataset"], row["matching"], int(row["point"])): row
            for row in metrics}
    subset = [3, 4, 5]
    fixed = w @ y[:, subset].astype(float)/N
    target = w @ cost[:, subset].astype(float)
    scores = {m: [] for m in methods}
    allocations = read_npz(folder/"allocations.npz")
    for s in seeds:
        selected = decision_checks(root, s, checks)
        for m in methods:
            prob = allocations[f"{s}_{m}_prob"]
            checks.close("policy mass", prob.sum(-1), np.ones((3, N)))
            require(np.all(prob >= 0), "negative mass")
            actions = np.vstack((selected["M3" if m == "Random" else m],
                                 np.zeros(N, int), np.full(N, 7)))
            _, distinct = np.unique(actions, axis=0, return_index=True)
            actions = actions[np.sort(distinct)]
            if m == "Random":
                x, ans = np.zeros_like(actions, float), np.zeros_like(actions, float)
                for d, f in sorted(set(zip(ds, fold))):
                    group = (ds == d) & (fold == f)
                    p = np.stack([(actions[:, group] == j).mean(1) for j in range(8)], 1)
                    x[:, group], ans[:, group] = p @ cost[group].T, p @ y[group].T
            else:
                x = cost[np.arange(N), actions]
                ans = y[np.arange(N), actions]
            totals = w.astype(float) @ x.T
            correct = w.astype(float) @ ans.T
            ref = independent_match(totals, correct, target)/N
            scores[m].append(ref)
            checks.close("cost rematch expectation", ref[0], (prob*y).sum((1, 2))/N)
            chosen = allocations[f"{s}_{m}_chosen"]
            require(np.isin(chosen, np.arange(8)).all() and
                    (np.take_along_axis(prob, chosen[:, :, None], 2) > 0).all(), "realization support")
            for d in SCOPE:
                keep = (ds == d) if d != "all" else np.ones(N, bool)
                for j, k in enumerate((4, 8, 16)):
                    row = rows[s, m, d, "global", k]
                    dist = prob[j, keep]
                    success = (dist*y[keep]).sum(1)
                    rescue = success[y[keep, 0] == 0].sum()
                    harm = (1-success[y[keep, 0] == 1]).sum()
                    freq = dist.mean(0)
                    values = dict(acc=success.mean(), input=(dist*cost[keep]).sum()/keep.sum(),
                                  output=(dist*output[keep]).sum()/keep.sum(), rescued=rescue,
                                  harmed=harm, net=success.mean()-y[keep, 0].mean(),
                                  mean_k=freq @ BUDGETS, closed=freq[0],
                                  retrieval_calls=keep.sum() if m in METHODS[1:] else keep.sum()*(1-freq[0]),
                                  reader_calls=keep.sum(), **{f"k{a}": b for a, b in zip(BUDGETS, freq)})
                    checks.close("P3 original-answer lookup", [float(row[t]) for t in values],
                                 list(values.values()), 1e-8)
                    if d == "all":
                        checks.close("matched inputs", values["input"], target[0, j]/N, 1e-8)
                    else:
                        local = rows[s, m, d, "local", k]
                        xmean, ymean = x[:, keep].mean(1), ans[:, keep].mean(1)
                        cost_at = np.array([[cost[keep, subset[j]].mean()]])
                        expected = independent_match(xmean[None], ymean[None], cost_at)[0, 0]
                        checks.close("local matched lookup", [float(local["input"]), float(local["acc"])],
                                     [cost_at[0, 0], expected], 1e-8)
        print("P3 independently matched", s, flush=True)
    for row in read_csv(folder/"p3_paired.csv"):
        if row["dataset"] == "all":
            j = (4, 8, 16).index(int(row["point"]))
            right = np.stack(scores[row["right"]]) if row["right"] in scores else fixed[None]
            delta = np.stack(scores["M3"])-right
            check_ci("P3 rematched paired interval", delta[:, :, j].mean(0), row, checks)
