"""Deterministic conditional fits with independent train/outer shuffles and fold transforms."""
from collections import defaultdict
import csv
import json
import os
import sys
from time import perf_counter
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from .common import (BATCHES, DATASETS, SEED, SEEDS, check_files, git, implementation, inventory,
                     key, require, roots, rss, save, savez, seal, sealed, sha, stamp, table, verify)
from .config import (GROUPS, REFERENCES, COLUMNS, LOGIT, MIN_STD, specification)
from .features import validate
from .preflight import environment


def freeze(work):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    pf = sealed(work/"preflight.json")
    current = json.loads(json.dumps(specification()))
    require(current == pf["spec"] and environment() == pf["environment"], "settings drift")
    audit = sealed(work/"audit/complete.json")
    check_files(work/"audit", audit["artifacts"])
    require(audit["questions"] == 2000 and audit["valid"] == 68000 and
            audit["preflight"] == sha(work/"preflight.json"), "full audit prerequisite")
    data = sealed(work/"features/basic.json")
    verify(work/"features/basic.npz", data["sha256"])
    check_files_from_source(data["implementation"])
    code = implementation("config.py", "features.py", "stats.py", "train.py", "labels.py", "audit.py",
                          "encode.py", "corpus.py", "DocFreq.java")
    obj = dict(preflight=sha(work/"preflight.json"), audit=sha(work/"audit/complete.json"),
               basic=data["sha256"], spec=current, implementation=code, environment=environment())
    path = work/"freeze.json"
    if path.exists():
        lock = sealed(path)
        require(all(lock[k] == v for k, v in obj.items()), "frozen implementation differs")
    else:
        seal(path, dict(obj, git=git(), timestamp=stamp()))
    return sha(path)


def check_files_from_source(hashes):
    from .common import SRC
    check_files(SRC, hashes)


def load_data(work, basic=False):
    blocks = {}
    keys = None
    paths = ["basic"] if basic else ["basic", "corpus", "dense"]
    for name in paths:
        path = work/"features"/f"{name}.npz"
        info = sealed(path.with_suffix(".json"))
        check_files_from_source(info["implementation"])
        verify(path, info["sha256"])
        with np.load(path) as b:
            if keys is None:
                keys, lengths = b["keys"], b["length"]
            require(np.array_equal(b["keys"], keys), "feature keys")
            blocks.update({k: b[k] for k in b.files if k in COLUMNS})
    validate(blocks, len(keys))
    require(set(blocks) == ({"Q", "R", "R65"} if basic else set(COLUMNS)), "feature set")
    # Labels are joined after and independently of feature extraction.
    with (work/"audit/labels.csv").open() as f:
        data = list(csv.DictReader(f))
    require(len(set(map(tuple, keys))) == 2000 and np.array_equal(keys, [key(r) for r in data]), "key join")
    fold = np.array([int(r["fold"]) for r in data])
    batch = np.array([r["batch"] for r in data])
    closed = np.array([int(r["closed"]) for r in data])
    y = np.array([int(r["z"]) if r["z"] else -1 for r in data])
    require(((fold == -1) == (batch == "added")).all() and np.array_equal(y < 0, closed == 1),
            "eligibility")
    return keys, fold, batch, closed, y, lengths, blocks


def partition(fold, closed, f):
    candidates = np.flatnonzero(fold != f)
    held = np.flatnonzero(fold == f)
    return candidates[closed[candidates] == 0], held[closed[held] == 0]


def shuffle(ix, keys, batch, lengths, rng):
    groups = defaultdict(list)
    for i in ix:
        groups[keys[i, 0], batch[i]].append(i)
    mapping = np.arange(len(keys))
    singletons = 0
    for group in sorted(groups):
        ordered = sorted(groups[group], key=lambda i: (lengths[i], tuple(keys[i])))
        chunks = [ordered[j:j+10] for j in range(0, len(ordered), 10)]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2].extend(chunks.pop())
        for chunk in chunks:
            if len(chunk) == 1:
                singletons += 1
            else:
                mapping[chunk] = np.roll(chunk, int(rng.integers(1, len(chunk))))
    moved = mapping[ix]
    require(np.array_equal(np.sort(moved), np.sort(ix))
            and np.array_equal(keys[moved, 0], keys[ix, 0]) and np.array_equal(batch[moved], batch[ix])
            and (moved == ix).sum() == singletons, "shuffle constraints")
    return moved, singletons


def scale(x, train, test):
    ref = x[train]
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0)
    active = sd >= MIN_STD

    def transform(a):
        z = np.zeros_like(a, dtype=np.float64)
        z[:, active] = (a[:, active]-mu[active])/sd[active]
        return z / np.sqrt(len(mu))

    return transform(ref), transform(x[test]), mu, sd


def fit(blocks, names, train, test, y, donors):
    start = perf_counter()
    params, tr, va = {}, [], []
    for block in names:
        a, b = (train, test) if block == "Q" else donors
        x, v, mu, sd = scale(blocks[block], a, b)
        tr.append(x)
        va.append(v)
        params.update({block+"_mean": mu, block+"_std": sd})
    x, v = np.column_stack(tr), np.column_stack(va)
    require(x.dtype == np.float64 and v.dtype == np.float64 and np.isin(y[train], [0, 1]).all(), "dtype")
    ready = perf_counter()
    model = LogisticRegression(**LOGIT)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y[train])
    fitted = perf_counter()
    p = model.predict_proba(v)[:, 1]
    end = perf_counter()
    require(np.array_equal(model.classes_, [0, 1]) and model.n_iter_[0] < LOGIT["max_iter"], "convergence")
    params.update(coef=model.coef_, intercept=model.intercept_, classes=model.classes_,
                  columns=np.array([f"{g}.{c}" for g in names for c in COLUMNS[g]]))
    times = dict(prepare_s=ready-start, fit_s=fitted-ready, predict_s=end-fitted,
                 iterations=int(model.n_iter_[0]), converged=1)
    return p, params, times


def reference(method, keys, train, val, y):
    base = y[train].mean()
    if method == "constant":
        return np.full(len(val), base)
    require(method == "identity", "reference")
    rates = {d: y[train[keys[train, 0] == d]].mean() for d in set(keys[train, 0])}
    return np.array([rates.get(d, base) for d in keys[val, 0]])


def variants():
    yield from ((name, SEED) for name in (*GROUPS, *REFERENCES))
    yield from (("E4-shuffle", s) for s in SEEDS)


def name_for(name, seed):
    return f"{name}-{seed}" if name == "E4-shuffle" else name


def fit_fold(data, f, method, rng):
    keys, fold, batch, closed, y, lengths, blocks = data
    train, val = partition(fold, closed, f)
    require(len(train)+len(val) == 1285 and (fold == f).sum() == 200 and
            np.all(batch[val] == "original") and np.all(fold[train] != f) and
            (batch[train] == "added").sum() == 614, "partition")
    if method == "E4-shuffle":
        a, sa = shuffle(train, keys, batch, lengths, rng)
        b, sb = shuffle(val, keys, batch, lengths, rng)
        donors, singletons = (a, b), sa+sb
    else:
        donors, singletons = (train, val), 0
    if method in REFERENCES:
        t = perf_counter()
        p = reference(method, keys, train, val, y)
        params, times = {}, dict(prepare_s=0., fit_s=0., predict_s=perf_counter()-t,
                                  iterations=0, converged=None)
    else:
        names = GROUPS["E4" if method == "E4-shuffle" else method]
        p, params, times = fit(blocks, names, train, val, y, donors)
    require(np.isfinite(p).all(), "invalid probabilities")
    return dict(train=train, val=val, donor_train=donors[0], donor_val=donors[1], p=p,
                **params), dict(n_train=len(train), n_outer=len(val), singletons=singletons,
                                peak_mib=rss(), **times)


def run(work, smoke=False):
    frozen = freeze(work)
    root = work/("smoke_fit" if smoke else "fit")
    lock = root/"complete.json"
    if lock.exists():
        obj = sealed(lock)
        require(obj["frozen"] == frozen, "fit lock")
        check_files(root, obj["artifacts"])
        return
    if not smoke:
        require(sealed(work/"smoke_fit/complete.json")["frozen"] == frozen, "smoke prerequisite")
    start = stamp()
    data = load_data(work, basic=smoke)
    keys, fold, batch, _, y, _, _ = data
    reports, predictions, files, splits = [], [], [], []
    methods = [("E0", SEED), ("E1", SEED), ("identity", SEED)] if smoke else list(variants())
    deps = {m: sha(work/f"features/{m}.npz") for m in (["basic"] if smoke else ["basic", "corpus", "dense"])}
    for method, seed in methods:
        name = name_for(method, seed)
        rng = np.random.default_rng(seed)
        seen = []
        for f in range(1 if smoke else 5):
            path = root/"models"/f"{name}_fold{f}.npz"
            meta = path.with_suffix(".json")
            if meta.exists():
                info = sealed(meta)
                require(info["frozen"] == frozen and info["features"] == deps, "model lineage")
                verify(path, info["sha256"])
                with np.load(path) as saved:
                    result = dict(saved)
                timing = info["timing"]
                rng.bit_generator.state = info["rng_state"]
            else:
                result, timing = fit_fold(data, f, method, rng)
                savez(path, **result)
                seal(meta, dict(frozen=frozen, features=deps, sha256=sha(path), timing=timing,
                                rng_state=rng.bit_generator.state))
            files.extend([path, meta, meta.with_suffix(".sha256.json")])
            reports.append(dict(method=method, seed=seed, fold=f, **timing))
            val = result["val"]
            if method == "E0":
                for part in ("train", "val"):
                    for i in result[part]:
                        splits.append(dict(dataset=keys[i, 0], split=keys[i, 1], qid=keys[i, 2],
                                           batch=batch[i], fold=f, partition=part, local_row=i))
            for i, p in zip(val, result["p"], strict=True):
                predictions.append(dict(dataset=keys[i, 0], split=keys[i, 1], qid=keys[i, 2], batch=batch[i],
                                        fold=f, method=method, seed=seed, z=y[i], p=float(p)))
            seen.extend(val)
        if not smoke:
            require(len(seen) == len(set(seen)) == 671 and y[seen].sum() == 210 and
                    set(seen) == set(np.flatnonzero((fold >= 0) & (y >= 0))), "OOF keys")
        print(name, "outer", len(seen), flush=True)
    for name, data_rows in [("oof", predictions), ("fits", reports), ("partitions", splits)]:
        path = root/f"{name}.csv"
        table(path, data_rows)
        files.append(path)
    seal(lock, dict(start=start, end=stamp(), artifacts=inventory(root, files), frozen=frozen,
                    features=deps, methods=len(methods), outer_rows=len(predictions)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(roots(sys.argv[1])[0], "--smoke" in sys.argv)
