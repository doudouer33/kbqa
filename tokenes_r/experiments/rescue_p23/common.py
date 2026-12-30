"""Immutable inputs and run-specific, content-checked checkpoints."""
from importlib.metadata import version
import os
import platform
from time import perf_counter

import numpy as np

from ..task2_rescue.common import (ROOT, DATASETS, K, POS, check_files, git,
                                   inventory, read, require, roots, rss, seal, sealed, sha,
                                   stamp, verify)
from ..task2_rescue.config import LOGIT

CODE = ROOT / "experiments/rescue_p23"
PROTOCOL = ROOT / "docs/protocol/RESCUE_P23.md"
CONFIG = PROTOCOL.with_suffix(".json")
verify(CONFIG, "11cc1c79774840dbfa237d33d4a5b9b5759beed04138a3e7b413653f22ee903f")
verify(PROTOCOL, "42416106bc220532fd52f936598bbc80c0c3db2b46d58a4df5089ed9df3dbe48")
CFG = read(CONFIG)
P1, OLD_RESULTS = roots(CFG["source"])
MTL = ROOT / "results/multitask"
T = CFG["train"]
METHODS = tuple(CFG["models"])
SEEDS = tuple(CFG["seeds"])
SCOPE = ("all", *DATASETS)
SLOTS = np.array(CFG["a_slots"])
BUDGETS = np.array(K)
N = 1000
require(tuple(CFG["budgets"]) == K and len(POS) == len(SLOTS)
        and all(LOGIT[k] == v for k, v in CFG["logit"].items()), "P1 constants")


def paths(run):
    require(run.startswith("p23") and len(run) > 3, "use a new p23-prefixed run ID")
    return roots(run)


def cpu():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("HF_HUB_OFFLINE") == "1"
            and all(os.environ.get(f"{s}_NUM_THREADS") == "1" for s in ("OMP", "MKL", "OPENBLAS")),
            "offline CPU only, one BLAS thread per worker")
    return dict(python=platform.python_version(), **{p: version(p) for p in (
        "numpy", "scipy", "scikit-learn", "torch", "matplotlib", "pandas", "ujson")})


def read_npz(path, names=None):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in (data.files if names is None else names)}


def signature(*modules):
    paths = [PROTOCOL, CONFIG, CODE/"common.py", *[CODE/f"{m}.py" for m in modules]]
    paths.extend(ROOT/"experiments/task2_rescue"/(m+".py") for m in
                 ("common", "features", "config", "train", "stats", "evaluate"))
    return inventory(ROOT, paths)


class Stage:
    """One immutable artifact list per stage. Reuse requires its exact dependencies."""

    def __init__(self, root, name, modules, dependencies):
        self.root = root
        self.lock = root/name/"complete.json"
        self.start = stamp()
        self.clock = perf_counter()
        self.spec = dict(source=signature(*modules), environment=cpu(), deps=dependencies)
        self.cached = self.lock.exists()
        if self.cached:
            meta = sealed(self.lock)
            require(meta["spec"] == self.spec, f"{name} dependency drift, use a fresh run")
            check_files(self.root, meta["files"])
            print(name, "verified cache", len(meta["files"]), flush=True)
        else:
            self.lock.parent.mkdir(parents=True, exist_ok=True)

    def finish(self, files, **stats):
        require(not self.cached, "already finished")
        seal(self.lock, dict(start=self.start, end=stamp(), git=git(), spec=self.spec,
                             files=inventory(self.root, files), rss_mib=rss(),
                             seconds=perf_counter()-self.clock, **stats))
        print(self.lock.parent.name, "ok", len(files), "files", stamp(), flush=True)


def validated(root, name):
    lock = root/name/"complete.json"
    meta = sealed(lock)
    check_files(ROOT, meta["spec"]["source"])
    require(meta["spec"]["environment"] == cpu(), "environment drift")
    check_files(root, meta["files"])
    return sha(lock)


def mask(ds, d):
    return np.ones(len(ds), bool) if d == "all" else ds == d


def sorted_indices(keys, which):
    return np.array(sorted(np.flatnonzero(which), key=lambda i: tuple(keys[i])), dtype=int)


def fold_indices(fold, f):
    train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
    require(len(train) == 1800 and len(test) == 200 and (test < N).all()
            and (train >= N).sum() == N, "outer isolation")
    return train, test


def mean_sd(array):
    return dict(mean=np.mean(array), seed_sd=np.std(array, ddof=1) if len(array) > 1 else np.nan)


def load_a(root):
    # This is the only store used for fitting. No B orders, outputs, status or gold.
    return read_npz(root/"input/train.npz")


def policy_data(root):
    return read_npz(root/"input/lookup.npz")
