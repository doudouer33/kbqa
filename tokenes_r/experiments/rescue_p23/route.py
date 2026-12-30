"""Deployable decisions and cost-only interpolation. No evaluation labels here."""
import sys

import numpy as np

from ..task2_rescue.common import require, savez
from .common import (BUDGETS, CFG, METHODS, N, SEEDS, Stage, paths, read_npz, validated)

LAMBDAS = np.r_[0., np.logspace(*CFG["lambda_log10"])]
LEGACY = CFG["historical_grid"]
POLICIES = ("Train-hull", "Dataset", "Random", "L6", "MTL", *METHODS)
POST = frozenset(METHODS[1:])


def gains(c, r, a, b):
    """Each term explicitly conditions on the relevant population."""
    require(c.shape == (len(r), 1) and r.ndim == 1 and a.shape == b.shape == (len(r), 7)
            and all(np.all((v >= 0) & (v <= 1)) for v in (c, r, a, b)), "bad probabilities")
    return np.column_stack((np.zeros(len(r)), (1-c)*r[:, None]*a-c*b))


def decisions(gain, delta, grid=LAMBDAS):
    """A constant subtracted from all utilities of the same question is immaterial."""
    require(gain.shape == delta.shape and gain.shape[1] == 8 and np.isfinite(gain).all()
            and np.all(delta[:, 0] == 0) and (np.diff(delta, axis=1) > 0).all(), "gain or cost")
    choices = np.stack([np.argmax(gain-lam*(delta/1000), axis=1) for lam in grid]).astype(np.int8)
    require((np.diff(choices, axis=0) <= 0).all(), "non-monotonic lambda scan")
    return choices


def build(r, fixed, legacy, seed):
    """Route the entire fold, even if the model happened to err on the closed answer."""
    output, nets = {}, {}
    for method in METHODS:
        group = "query" if method == "Q-only" else "full"
        c, a, b = (fixed[group+"_"+s] for s in ("c", "a", "b"))
        nets[method] = gains(c, r[method], a, b)
        output[method] = decisions(nets[method], fixed["delta"])
    for method, group in (("Train-hull", "global"), ("Dataset", "dataset")):
        output[method] = decisions(fixed[group+"_acc"], fixed[group+"_delta"])
    output["L6"] = legacy["L6"].astype(np.int8)
    output["MTL"] = legacy["MTL"][SEEDS.index(seed)].astype(np.int8)
    require(all(a.shape[1] == N and np.isin(a, np.arange(8)).all() for a in output.values()), "budget")
    return output, nets


def candidates(method, chosen, ds, fold):
    """Add boundary policies last so duplicates resolve in favour of the scan."""
    base = chosen["M3" if method == "Random" else method]
    values = LEGACY if method in ("L6", "MTL") else LAMBDAS
    require(len(base) == len(values), "scan length")
    raw = np.vstack((base, np.zeros((1, len(ds)), np.int8), np.full((1, len(ds)), 7, np.int8)))
    # Duplicate decisions have exactly the same consequences for every resample.
    _, idx = np.unique(raw, axis=0, return_index=True)
    ids = np.sort(idx)
    prob = np.eye(8)[raw[ids]]
    if method == "Random":
        for d, f in sorted(set(zip(ds, fold))):
            ix = (ds == d) & (fold == f)
            prob[:, ix] = prob[:, ix].mean(1, keepdims=True)
    require(np.allclose(prob.sum(-1), 1), "policy probabilities")
    return ids, prob, values


def bracket(costs, target):
    """First row attaining either adjacent cost on each draw, with deterministic ties.

    costs: draws x policies, target: draws x budgets. No quality information is used.
    """
    require(costs.ndim == 2 and target.ndim == 2 and len(costs) == len(target)
            and np.isfinite(costs).all() and np.isfinite(target).all(), "invalid cost")
    lo, hi, alpha = [], [], []
    for t in target.T:
        diff = costs-t[:, None]
        diff[abs(diff) < 1e-9] = 0
        a = np.where(diff <= 0, -diff, np.inf).argmin(1)
        b = np.where(diff >= 0, diff, np.inf).argmin(1)
        index = np.arange(len(t))
        l, h = costs[index, a], costs[index, b]
        beta = np.divide(t-l, h-l, out=np.zeros(len(t)), where=(h-l) > 1e-9)
        require(np.all((0 <= beta) & (beta <= 1)) and
                np.allclose(l+beta*(h-l), t, atol=1e-8, rtol=0), "unbracketed cost")
        lo.append(a)
        hi.append(b)
        alpha.append(beta)
    return np.stack(lo, 1), np.stack(hi, 1), np.stack(alpha, 1)


def interpolate(values, bounds):
    a, b, beta = bounds
    left, right = (np.take_along_axis(values, index, axis=1) for index in (a, b))
    return left+(right-left)*beta


def mix(prob, bounds, draw=0):
    a, b, beta = (x[draw] for x in bounds)
    return prob[a]+(prob[b]-prob[a])*beta[:, None, None]


def realize(prob, u):
    require(np.allclose(prob.sum(-1), 1) and np.all((0 <= u) & (u < 1)), "allocation")
    return (prob.cumsum(-1)[..., :-1] <= u[..., None]).sum(-1)


def route(root, seed):
    deps = {s: validated(root, s) for s in (f"oof/{seed}", "fixed", "history")}
    stage = Stage(root, f"route/{seed}", ["route"], deps)
    if stage.cached:
        return
    r = read_npz(root/f"oof/{seed}/r.npz")
    fixed = read_npz(root/"fixed/predictions.npz")
    hist = read_npz(root/"history/budgets.npz")
    decisions_by_policy, gains_by_method = build(r, fixed, hist, seed)
    out = root/f"route/{seed}"
    savez(out/"decisions.npz", **decisions_by_policy)
    savez(out/"gain.npz", **gains_by_method)
    stage.finish([out/"decisions.npz", out/"gain.npz"], seed=seed)


if __name__ == "__main__":
    root = paths(sys.argv[1])[0]
    for seed in SEEDS[:1] if sys.argv[2] == "first" else SEEDS:
        route(root, seed)
