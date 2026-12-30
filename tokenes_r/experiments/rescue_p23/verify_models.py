"""Second implementation: audit fitting populations, numerical transforms and predictions."""
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..task2_rescue.common import require
from .common import METHODS, N, P1, SLOTS, T, read_npz


class Checks:
    def __init__(self):
        self.items = {}

    def close(self, name, actual, expected, tol=1e-10):
        a = np.asarray(actual)
        b = np.asarray(expected)
        require(a.shape == b.shape and np.allclose(a, b, atol=tol, rtol=0, equal_nan=True), name)
        error = np.abs(a.astype(float)-b.astype(float))
        value = float(np.max(error[np.isfinite(error)], initial=0))
        record = self.items.setdefault(name, dict(check=name, comparisons=0, max_abs=0., tolerance=tol))
        record["max_abs"] = max(record["max_abs"], value)
        record["comparisons"] += 1


def nonlinear_inputs(data, model, ix, test, blocks, checks, phase=""):
    values = []
    total = sum(data[key].shape[1] for key in blocks)
    for key in blocks:
        x = data[key]
        mu = x[ix].mean(axis=0)
        sd = np.sqrt(np.mean((x[ix]-mu)**2, axis=0))
        checks.close("neural training mean", model[phase+key+"_mu"], mu)
        checks.close("neural training sd", model[phase+key+"_sd"], sd)
        z = (x[test]-mu)/np.where(sd < 1e-8, np.inf, sd)
        values.append(z.clip(-5, 5)*np.sqrt(total/len(blocks)/z.shape[1]))
    return np.concatenate(values, axis=-1).astype(np.float32)


def check_neural(root, seeds, data, checks, replay=True):
    from .train import fit_one, torch_cpu
    torch_cpu()
    fold, closed = data["fold"], data["closed"]
    for seed in seeds:
        oof = read_npz(root/f"oof/{seed}/r.npz")
        for f in range(5):
            train = np.where((fold != f) & (closed == 0))[0]
            test = np.where(fold == f)[0]
            common_val = None
            for method in METHODS:
                model = read_npz(root/f"fits/{seed}/{f}/{method}/fit.npz")
                checks.close("P2 outer train", model["train"], train)
                checks.close("P2 all-question OOF", model["test"], test)
                val, fit = model["val"], model["fit"]
                checks.close("P2 disjoint inner split", np.sort(np.r_[fit, val]), train)
                require((val < N).all() and (fit >= N).sum() == 614 and
                        (common_val is None or np.array_equal(common_val, val)), "inner membership")
                common_val = val
                selected = 1+np.argmin(model["inner_curve"][:, -1])
                checks.close("inner BCE epoch", model["chosen"], selected)
                require(len(model["curve"]) == selected and
                        (len(model["inner_curve"])-selected == T["patience"] or
                         len(model["inner_curve"]) == T["max_epochs"]), "stopping")
                blocks = "Q" if method == "Q-only" else "QRDS"
                for phase, ix, held in (("inner_", fit, val), ("", train, test)):
                    x = nonlinear_inputs(data, model, ix, held, blocks, checks, phase)
                    if method in ("M3", "M2", "M4", "M3-noRank"):
                        for j, size in enumerate(SLOTS):
                            loc = data["positions"][ix, int(method == "M4"), j, :size].astype(float)
                            checks.close("position mean valid A only", model[phase+"pos_mu"][j, 0],
                                         loc.mean((0, 1)))
                            checks.close("position sd valid A only", model[phase+"pos_sd"][j, 0],
                                         loc.std((0, 1)))
                h = np.maximum(0, x @ model["net_shared.0.weight"].T+model["net_shared.0.bias"])
                r = expit(h @ model["net_main.weight"].T+model["net_main.bias"])[:, 0]
                checks.close("r NumPy from original features only", r, oof[method][test], 2e-6)
                checks.close("OOF assembled r", model["r"], oof[method][test], 0)
                y = data["ya"][train]
                valid = (y >= 0).sum(2)
                require((valid == SLOTS).all() and (valid.sum(1) == 23).all(), "P2 A slots")
                if method not in ("M0", "Q-only"):
                    hits = (y == 1).sum(2)
                    rate = ((hits > 0) & (hits < valid)).any(1).mean()
                    checks.close("ranking support", model["fraction"], rate, 1e-7)
                if replay and seed == 42 and f == 0:
                    alt, _ = fit_one(data, method, seed, f)
                    require(model.keys() == alt.keys(), "refit arrays")
                    for key in alt:
                        checks.close("fold 0 refit", model[key], alt[key], 0)
        print("P2 scope and model replay", seed, flush=True)


def check_fixed(root, data, checks):
    cache = read_npz(root/"fixed/predictions.npz")
    costs = read_npz(root/"input/cost.npz")["inp"]
    ds, fold = data["keys"][:, 0], data["fold"]
    y = np.column_stack((data["closed"], data["ya"][:, :, 0]))
    for f in range(5):
        outer = np.flatnonzero(fold == f)
        train = np.flatnonzero(fold != f)
        checks.close("incremental train-only input", cache["delta"][outer],
                     np.tile(np.mean(costs[train], 0)-np.mean(costs[train, 0]), (200, 1)))
        for d in ["global", *np.unique(ds)]:
            ix, held = (train, outer) if d == "global" else (train[ds[train] == d], outer[ds[outer] == d])
            kind = "global" if d == "global" else "dataset"
            checks.close("budget baseline train quality", cache[kind+"_acc"][held],
                         np.tile(y[ix].mean(0), (len(held), 1)))
            checks.close("budget baseline train input", cache[kind+"_delta"][held],
                         np.tile(costs[ix].mean(0)-costs[ix, 0].mean(), (len(held), 1)))
        for kind, names in (("query", "Q"), ("full", "QRDS")):
            for task in ("c", "a", "b"):
                name = kind+"_"+task
                fit = read_npz(root/f"fixed/{name}_{f}.npz")
                if task == "a":
                    ix = train[(y[train, 0] == 0) & y[train, 1:].any(1)]
                    labels = y[ix, 1:]
                elif task == "b":
                    ix = train[y[train, 0] == 1]
                    labels = 1-y[ix, 1:]
                else:
                    ix, labels = train, y[train, :1]
                checks.close(f"task {task} training eligibility", ix, fit["train"], 0)
                checks.close(f"task {task} target rate", labels.mean(0), fit["prevalence"])
                checks.close("fixed test keys", outer, fit["test"], 0)
                parts = []
                for key in names:
                    a = data[key]
                    mu, sd = a[ix].mean(0), a[ix].std(0)
                    checks.close("fixed mean", mu, fit[key+"_mu"])
                    checks.close("fixed sd", sd, fit[key+"_sd"])
                    parts.append((a[outer]-mu)/np.where(sd >= 1e-8, sd, np.inf)/np.sqrt(a.shape[1]))
                p = expit(np.column_stack(parts) @ fit["coef"].T+fit["intercept"])
                constant = fit["iterations"] == 0
                require((np.ptp(labels, axis=0) == 0).tolist() == constant.tolist(), "constant outputs")
                p[:, constant] = labels[0, constant]
                checks.close("fixed c,a,b predictions", p, cache[name][outer])


def check_logit(root, data, checks):
    fold, z = data["fold"], data["z"]
    control = read_npz(root/"control/oof.npz")
    for m in ("E0", "E1", "QD", "E3", *(f"D-shuffle-{s}" for s in range(42, 62))):
        names = {"E0": "Q", "E1": "QR", "QD": "QD"}.get(m, "QRD")
        oof = np.full(N, np.nan)
        for f in range(5):
            a = read_npz(root/f"control/{m}_{f}.npz")
            tr = np.flatnonzero((fold != f) & (z >= 0))
            test = np.flatnonzero((fold == f) & (z >= 0))
            checks.close("LR outer train", tr, a["train"], 0)
            checks.close("LR outer validation", test, a["test"], 0)
            if m.startswith("D-shuffle"):
                old = read_npz(P1/f"fit/models/E4-shuffle-{m[10:]}_fold{f}.npz",
                               ["donor_train", "donor_val"])
                for part, ix in (("train", tr), ("test", test)):
                    donors = a["donor_"+part]
                    checks.close("D donors same P1 mapping", old["donor_train" if part == "train" else
                                                               "donor_val"], donors, 0)
                    require(np.all(donors != ix) and np.array_equal(np.sort(donors), ix)
                            and np.array_equal(data["keys"][donors, 0], data["keys"][ix, 0])
                            and np.array_equal(donors >= N, ix >= N), "D donors")
            held_parts, tr_parts = [], []
            for key in names:
                x = data[key]
                mu, sd = x[tr].mean(0), x[tr].std(0)
                checks.close("control means", a[key+"_mean"], mu)
                checks.close("control sd", a[key+"_std"], sd)
                for bucket, ix, label in ((tr_parts, tr, "train"), (held_parts, test, "test")):
                    moved = a["donor_"+label] if key == "D" and m.startswith("D-shuffle") else ix
                    bucket.append((x[moved]-mu)/np.where(sd >= 1e-8, sd, np.inf)/np.sqrt(x.shape[1]))
            p = expit(np.column_stack(held_parts) @ a["coef"][0]+a["intercept"][0])
            oof[test] = p
            # Check the L2 first-order condition on the exact recipient/donor design.
            x = np.column_stack(tr_parts)
            residual = expit(x @ a["coef"][0]+a["intercept"][0])-z[tr]
            gradient = np.r_[x.T @ residual+a["coef"][0], residual.sum()]/len(tr)
            checks.close("LR Q,R retained optimality", gradient, np.zeros_like(gradient), 1e-5)
        checks.close("supplementary probabilities", oof[control["ix"]], control[m])
