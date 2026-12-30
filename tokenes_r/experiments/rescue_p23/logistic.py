"""P1-matched controls and P3 fixed tasks. Independent per-task training sets."""
import hashlib
import sys
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ..learning_curve.train import sha_code
from ..task2_rescue.common import (DATASETS, LC, SEEDS as SHUFFLES, STRING, require,
                                  savez, sha, table)
from ..task2_rescue.config import LOGIT
from ..task2_rescue.evaluate import read_csv, read_oof
from ..task2_rescue.train import fit, shuffle, scale
from .common import (BUDGETS, CFG, MTL, N, P1, SEEDS, Stage, fold_indices, load_a,
                     paths, read_npz, sorted_indices, validated)

CONTROL = {"E0": "Q", "E1": "QR", "E3": "QRD", "QD": "QD"}
BLOCKS = {"query": "Q", "full": "QRDS"}


def d_control(data, train, test, rng):
    """The donor replaces only D. Q and R stay attached to the recipient."""
    arrays = {}
    for label, ix in (("train", train), ("test", test)):
        donor, singletons = shuffle(ix, data["keys"], np.where(data["fold"] < 0, "added", "original"),
                                    data["length"], rng)
        arrays["donor_"+label] = donor
        arrays["single_"+label] = singletons
    keep = np.arange(len(data["z"]))
    keep[train], keep[test] = arrays["donor_train"], arrays["donor_test"]
    blocks = {"Q": data["Q"], "R": data["R"], "D": data["D"][keep]}
    p, params, meta = fit(blocks, "QRD", train, test, data["z"], (train, test))
    return p, dict(**params, **arrays), meta


def control(root):
    stage = Stage(root, "control", ["logistic"], dict(inputs=validated(root, "input"),
                  old=sha(P1/"fit/complete.json")))
    if stage.cached:
        return
    data = load_a(root)
    z, fold = data["z"], data["fold"]
    ix = sorted_indices(data["keys"], (fold >= 0) & (z >= 0))
    keys, _, _, y, _, old = read_oof(P1)
    require(np.array_equal(data["keys"][ix], keys) and np.array_equal(z[ix], y), "P1 controls")
    folder = root/"control"
    paths, records, preds = [], [], {}
    for method in (*CONTROL, *(f"D-shuffle-{s}" for s in SHUFFLES)):
        shuffled = method.startswith("D-shuffle")
        rng = np.random.default_rng(int(method.split("-")[-1])) if shuffled else None
        oof = np.full(N, np.nan)
        for f in range(5):
            train, test = fold_indices(fold, f)
            train = train[z[train] >= 0]
            test = test[z[test] >= 0]
            if shuffled:
                p, params, meta = d_control(data, train, test, rng)
                previous = P1/f"fit/models/E4-shuffle-{method.split('-')[-1]}_fold{f}.npz"
                with np.load(previous) as prev:
                    require(np.array_equal(prev["donor_train"], params["donor_train"])
                            and np.array_equal(prev["donor_val"], params["donor_test"]), "P1 donors")
            else:
                p, params, meta = fit(data, CONTROL[method], train, test, z, (train, test))
            oof[test] = p
            records.append(dict(method=method, fold=f, train=len(train), test=len(test),
                                unmoved=int(params.get("single_train", 0)+params.get("single_test", 0)),
                                **meta))
            path = folder/f"{method}_{f}.npz"
            savez(path, train=train, test=test, p=p, **params)
            paths.append(path)
        require(np.array_equal(np.isfinite(oof), z[:N] >= 0), "OOF control scope")
        preds[method] = oof[ix]
        if method in old:
            require(np.max(abs(old[method]-preds[method])) < 1e-10, "P1 predictions")
    errors = {m: float(np.max(abs(old[m]-preds[m]))) for m in ("E0", "E1", "E3")}
    savez(folder/"oof.npz", ix=ix, **preds)
    table(folder/"fits.csv", records)
    stage.finish(paths+[folder/"oof.npz", folder/"fits.csv"], max_p1_error=errors, fits=len(records))


def task_mask(train, closed, z):
    return {"c": train, "a": train[(closed[train] == 0) & (z[train] == 1)],
            "b": train[closed[train] == 1]}


def multiple(data, names, ix, test, labels):
    """Binary relevance, one Logistic Regression per column with a shared scaler."""
    parts, held, params = [], [], {}
    for key in names:
        part, val, params[key+"_mu"], params[key+"_sd"] = scale(data[key], ix, test)
        parts.append(part)
        held.append(val)
    x, xv = np.column_stack(parts), np.column_stack(held)
    coef, offset, predictions, iterations = [], [], [], []
    for y in labels.T:
        require(np.isin(y, [0, 1]).all(), "non-binary target")
        if np.ptp(y) == 0:
            coef.append(np.zeros(x.shape[1]))
            offset.append(0.)
            iterations.append(0)
            predictions.append(np.full(len(test), float(y[0])))
            continue
        model = LogisticRegression(**LOGIT)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(x, y)
        coef.append(model.coef_[0])
        offset.append(model.intercept_[0])
        predictions.append(model.predict_proba(xv)[:, 1])
        iterations.append(int(model.n_iter_[0]))
    return dict(train=ix, test=test, coef=np.stack(coef), intercept=np.array(offset),
                iterations=np.array(iterations), prevalence=labels.mean(0),
                p=np.stack(predictions, axis=1), **params)


def fixed_tasks(root):
    stage = Stage(root, "fixed", ["logistic"], dict(inputs=validated(root, "input")))
    if stage.cached:
        return
    data = load_a(root)
    cost = read_npz(root/"input/cost.npz")["inp"]
    out = root/"fixed"
    orig = data["ya"][:, :, 0]
    closed, z = data["closed"], data["z"]
    labels = {"c": closed[:, None], "a": orig, "b": 1-orig}
    y = np.column_stack((closed, orig))
    results = {name: np.full((N, 8), np.nan) for name in
               ("delta", "global_delta", "global_acc", "dataset_delta", "dataset_acc")}
    paths, records = [], []
    ds = data["keys"][:, 0]
    for f in range(5):
        train, test = fold_indices(data["fold"], f)
        for method, blocks in BLOCKS.items():
            for task, ix in task_mask(train, closed, z).items():
                group = method+"_"+task
                model = multiple(data, blocks, ix, test, labels[task][ix])
                results.setdefault(group, np.full((N, model["p"].shape[1]), np.nan))[test] = model["p"]
                path = out/f"{group}_{f}.npz"
                savez(path, **model)
                paths.append(path)
                records.append(dict(input=method, task=task, fold=f, train=len(ix),
                                    added=int((ix >= N).sum()), n_outputs=model["p"].shape[1],
                                    constants=int((model["iterations"] == 0).sum()),
                                    max_iter=int(model["iterations"].max())))
        results["delta"][test] = (cost[train]-cost[train, :1]).mean(0)
        for d in ("global", *DATASETS):
            a, b = (train, test) if d == "global" else (train[ds[train] == d], test[ds[test] == d])
            kind = "global" if d == "global" else "dataset"
            results[kind+"_delta"][b] = (cost[a]-cost[a, :1]).mean(0)
            results[kind+"_acc"][b] = y[a].mean(0)
    require(all(np.isfinite(v).all() for v in results.values()) and
            (np.diff(results["delta"], axis=1) > 0).all(), "missing fixed OOF outputs")
    table(out/"tasks.csv", records)
    savez(out/"predictions.npz", **results)
    stage.finish(paths+[out/"tasks.csv", out/"predictions.npz"], fits=150)


def legacy_l6(data):
    """Reconstruct the keys of the *existing* learning-curve fits, without fitting anything."""
    old = read_npz(STRING, ("A", "soft"))
    new = read_npz(LC/"labels.npz", ("A", "soft"))
    labels = {name: np.concatenate((old[name], new[name])) for name in old}
    score = np.empty(N)
    p = np.empty((N, 7))
    hashes = {}
    for f in range(5):
        train, test = fold_indices(data["fold"], f)
        digest = hashlib.sha256(f"L6/1/{sha_code()}".encode())
        for a in (train, data["Q"][train], labels["A"][train], labels["soft"][train]):
            digest.update(a.tobytes())
        path = LC/"fits"/(digest.hexdigest()+".npy")
        hashes[str(path)] = sha(path)
        params = np.load(path)
        score[test] = data["Q"][test] @ params[:-7]
        p[test] = expit(score[test, None]-params[-7:].cumsum())
    with np.load(LC/"oof.npz") as ref:
        for seed in SEEDS:
            require(np.max(abs(score-ref[f"main_{seed}_1800_L6"])) < 1e-10, "L6 linear score")
    return np.stack([(p > 1-d).sum(1) for d in CFG["historical_grid"]]), hashes


def history(root):
    data = load_a(root)
    l6, hashes = legacy_l6(data)
    stage = Stage(root, "history", ["logistic"], dict(inputs=validated(root, "input"), **hashes,
                  csv=sha(MTL/"predictions.csv"), scores=sha(LC/"oof.npz")))
    if stage.cached:
        return
    rows = read_csv(MTL/"predictions.csv")
    index = {tuple(q): i for i, q in enumerate(data["keys"][:N])}
    mtl = np.full((5, 9, N), -1, dtype=int)
    for r in rows:
        key = (r["dataset"], r["split"], r["qid"])
        i, s = index[key], SEEDS.index(int(r["seed"]))
        require(int(r["fold"]) == data["fold"][i] and mtl[s, 0, i] == -1, "MTL OOF alignment")
        require(BUDGETS[l6[4, i]] == int(r["L6"]) and r["MTL"] == r["t5"], "legacy default")
        pos = float(r["positive_index"])
        require(pos.is_integer() and 1 <= pos <= 7, "MTL positive index")
        for j, threshold in enumerate(CFG["historical_grid"]):
            chosen = int(pos) if float(r["need"]) >= threshold else 0
            require(BUDGETS[chosen] == int(r[f"t{j+1}"]), "MTL threshold")
            mtl[s, j, i] = chosen
    require(len(rows) == 5000 and (mtl >= 0).all() and (mtl[:, 4] > 0).sum() == 1, "MTL keys")
    path = root/"history/budgets.npz"
    savez(path, L6=l6, MTL=mtl)
    stage.finish([path], folds=5)


if __name__ == "__main__":
    root = paths(sys.argv[1])[0]
    {"control": control, "fixed": fixed_tasks, "history": history}[sys.argv[2]](root)
