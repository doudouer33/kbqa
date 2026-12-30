"""Cost-only matching, a single-answer lookup, and paired draws with cost rematching."""
from collections import defaultdict
import sys

import numpy as np
import pandas as pd

from ..task2_rescue.common import require, savez
from ..task2_rescue.evaluate import export
from ..task2_rescue.stats import interval
from .common import (BUDGETS, CFG, N, SCOPE, SEEDS, Stage, mask, paths, policy_data,
                     read_npz, validated)
from .route import (POLICIES, POST, bracket, candidates, interpolate, mix, realize)

POINTS = CFG["cost_points"]
J = np.searchsorted(BUDGETS, POINTS)
FIX = ["Closed" if k == 0 else f"Fixed-{k}" for k in BUDGETS]


def expected(prob, matrix):
    """Policies x questions x 8 times a question-specific lookup."""
    return np.einsum("pnk,nk->pn", prob, matrix, optimize=False)


def outcomes(prob, data):
    acc = expected(prob, data["acc"])
    cost = expected(prob, data["inp"])
    closed = data["acc"][:, 0]
    return dict(acc=acc, input=cost, output=expected(prob, data["out"]),
                rescue=acc*(1-closed), harm=(1-acc)*closed)


def results(method, prob, values, ix):
    n = int(ix.sum())
    freq = prob[:, ix].mean(axis=1)
    means = {k: v[:, ix].mean(1) for k, v in values.items()}
    for i, dist in enumerate(freq):
        y = {k: v[i] for k, v in means.items()}
        rescued, harmed = n*y.pop("rescue"), n*y.pop("harm")
        yield dict(n=n, **y, mean_k=dist @ BUDGETS, closed=dist[0], reader_calls=n,
                   retrieval_calls=n if method in POST else n*(1-dist[0]),
                   doc_vectors=n*64 if method in POST else 0, rescued=rescued, harmed=harmed,
                   net=(rescued-harmed)/n, **{f"k{k}": x for k, x in zip(BUDGETS, dist)})


def empirical_hull(cost, acc):
    """Offline plotting reference only. Never passed to a decision or matching function."""
    stack = []
    for i in np.argsort(cost, kind="stable"):
        while len(stack) > 1:
            a, b = stack[-2:]
            if (acc[b]-acc[a])*(cost[i]-cost[b]) > (acc[i]-acc[b])*(cost[b]-cost[a]):
                break
            stack.pop()
        stack.append(int(i))
    return stack


def rematch(w, candidate_in, candidate_acc, target_in):
    """Freeze model outputs. Vary input-only mixing ratios with the question sample."""
    n = w.sum(1, keepdims=True)
    target = (w @ target_in)/n
    cost = (w @ candidate_in.T)/n
    idx = bracket(cost, target)
    acc = (w @ candidate_acc.T)/n
    return interpolate(acc, idx), idx


def summarize(root, part):
    seeds = SEEDS[:1] if part == "first" else SEEDS
    deps = {"input": validated(root, "input")}
    deps.update({str(s): validated(root, f"route/{s}") for s in seeds})
    stage = Stage(root, f"stats/{part}/routing", ["routing_eval", "route"], deps)
    if stage.cached:
        return
    out = stage.lock.parent
    data = policy_data(root)
    ds, fold = data["keys"][:, 0], data["fold"]
    w = read_npz(root/"input/draws.npz", ["w3"])["w3"].astype(float)
    require(np.all(w.sum(1) == N) and len(w) == 2001, "draw size")
    scopes = {d: mask(ds, d) for d in SCOPE}
    fixed, matched, raw, ratios, samples, grid, pairs, intervals = [], [], [], [], [], [], [], []
    store, dist = {}, defaultdict(list)
    fixed_prob = np.broadcast_to(np.eye(8)[:, None, :], (8, N, 8))
    lookup = outcomes(fixed_prob, data)
    for d, ix in scopes.items():
        costs = data["inp"][ix].mean(0)
        acc = data["acc"][ix].mean(0)
        hull = empirical_hull(costs, acc)
        weights = w[:, ix]
        f_draws = (weights @ data["acc"][ix])/ix.sum()
        for j, row in enumerate(results("Fixed", fixed_prob, lookup, ix)):
            ci = interval(f_draws[:, j])
            fixed.append(dict(method=FIX[j], dataset=d, k=BUDGETS[j], on_empirical_hull=int(j in hull),
                              hull_acc=np.interp(costs[j], costs[hull], acc[hull]),
                              low=ci["low"], high=ci["high"], **row))
        dist["Fixed", d] = [f_draws[:, J]]*len(seeds)
    for seed in seeds:
        chosen = read_npz(root/f"route/{seed}/decisions.npz")
        u = np.random.default_rng(seed).random(N)
        for method in POLICIES:
            ids, prob, params = candidates(method, chosen, ds, fold)
            values = outcomes(prob, data)
            for d, ix in scopes.items():
                # Raw sweeps, including lambda=0. Only unique policy rows are stored.
                for i, row in enumerate(results(method, prob, values, ix)):
                    if ids[i] < len(params):
                        raw.append(dict(seed=seed, method=method, dataset=d, index=ids[i],
                                        parameter=params[ids[i]], **row))
                scores, bounds = rematch(w[:, ix], values["input"][:, ix], values["acc"][:, ix],
                                         data["inp"][ix][:, J])
                dist[method, d].append(scores)
                alloc = mix(prob, bounds)
                table_values = outcomes(alloc, data)
                for i, row in enumerate(results(method, alloc, table_values, ix)):
                    target = data["inp"][ix, J[i]].mean()
                    require(abs(row["input"]-target) < 1e-8 and abs(scores[0, i]-row["acc"]) < 1e-12,
                            "matched cost or quality")
                    lo, hi, beta = (x[0, i] for x in bounds)
                    at_boundary = int(ids[lo] >= len(params) or ids[hi] >= len(params))
                    label = dict(seed=seed, method=method, dataset=d, point=POINTS[i])
                    matched.append(dict(**label, matching="global" if d == "all" else "local",
                                        boundary=at_boundary, **row))
                    ratios.append(dict(**label, left=int(ids[lo]), right=int(ids[hi]), right_p=beta,
                                       left_cost=values["input"][lo, ix].mean(),
                                       right_cost=values["input"][hi, ix].mean(),
                                       target=target, boundary=at_boundary))
                if d != "all":
                    continue
                # Preserve allocation probabilities and one concrete integer realization.
                actual = realize(alloc, u)
                store[f"{seed}_{method}_prob"] = alloc
                store[f"{seed}_{method}_chosen"] = actual
                concrete = np.eye(8)[actual]
                for i, row in enumerate(results(method, concrete, outcomes(concrete, data), ix)):
                    samples.append(dict(seed=seed, method=method, point=POINTS[i], **row))
                for subgroup, sub in list(scopes.items())[1:]:
                    for i, row in enumerate(results(method, alloc, table_values, sub)):
                        matched.append(dict(seed=seed, method=method, dataset=subgroup, point=POINTS[i],
                                            matching="global", boundary=int(ids[bounds[0][0, i]] >= len(params)
                                            or ids[bounds[1][0, i]] >= len(params)), **row))
                base_cost = values["input"].mean(1)[None]
                targets = np.unique(np.r_[np.geomspace(data["inp"][:, 0].mean(),
                                                      data["inp"][:, -1].mean(), 181),
                                          data["inp"].mean(0)])
                where = bracket(base_cost, targets[None, :])
                ys = interpolate(values["acc"].mean(1)[None], where)[0]
                for i, (cost, acc) in enumerate(zip(targets, ys)):
                    grid.append(dict(seed=seed, method=method, input=cost, acc=acc,
                                     boundary=int(max(ids[where[0][0, i]], ids[where[1][0, i]]) >= len(params))))
        print("matched", seed, flush=True)
    for method in (*POLICIES, "Fixed"):
        for d in scopes:
            diffs = np.stack(dist["M3", d])-np.stack(dist[method, d])
            stats = np.stack(dist[method, d])
            for i, k in enumerate(POINTS):
                name = method if method != "Fixed" else f"Fixed-{k}"
                intervals.append(dict(method=name, dataset=d, point=k, metric="acc",
                                      **interval(stats[:, :, i].mean(0))))
                if method != "M3":
                    pairs.append(dict(left="M3", right=name, dataset=d, point=k,
                                      primary=int(method == "M2" and k == 8 and d == "all"),
                                      **interval(diffs[:, :, i].mean(0))))
    require(len([r for r in pairs if r["primary"]]) == 1, "one primary")
    for r in pairs:
        if r["dataset"] == "all" and r["point"] == 8:
            print(r)
    # Only aggregate files are copied to the release directory.
    files = []
    tables = dict(fixed=fixed, p3_seeds=matched, p3_intervals=intervals, p3_paired=pairs,
                  p3_scan=raw, p3_mixtures=ratios, p3_realized=samples)
    for name, keys, records in (("p3_metrics", ["method", "matching", "dataset", "point"], matched),
                                ("p3_curve", ["method", "input"], grid)):
        data_frame = pd.DataFrame(records)
        groups = data_frame.drop(columns="seed").groupby(keys, sort=False)
        stats = groups.mean()
        stats["acc_sd"] = groups.acc.std()
        tables[name] = stats.reset_index().to_dict(orient="records")
    for name, records in tables.items():
        path = out/f"{name}.csv"
        export(path, records)
        files.append(path)
    savez(out/"allocations.npz", **store)
    stage.finish(files+[out/"allocations.npz"], seed_count=len(seeds), reps=len(w)-1)


if __name__ == "__main__":
    summarize(paths(sys.argv[1])[0], sys.argv[2])
