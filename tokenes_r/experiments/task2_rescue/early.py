"""Schedule independent frozen fits while the document encoder runs.

The model files are consumed verbatim by train.run's existing resume path. Only the
dependency registry is completed after D/S exist. No early outer metric is computed.
"""
import os
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .common import (SEED, check_files, implementation, inventory, require, roots, savez,
                     seal, sealed, sha, stamp, verify)
from .config import GROUPS, REFERENCES
from .features import validate
from .train import fit_fold, freeze, load_data

NAMES = [name for name, groups in GROUPS.items() if set(groups).isdisjoint({"D", "S"})] + list(REFERENCES)


def prepare(work):
    frozen = freeze(work)
    require(sealed(work/"smoke_fit/complete.json")["frozen"] == frozen, "fit smoke")
    root = work/"early"
    lock = root/"complete.json"
    if lock.is_file():
        existing = sealed(lock)
        require(existing["frozen"] == frozen, "early freeze")
        check_files(root, existing["artifacts"])
        return
    require(not (work/"fit").exists(), "a later fit already exists")
    start = stamp()
    data = load_data(work, basic=True)
    corpus = work/"features/corpus.npz"
    verify(corpus, sealed(corpus.with_suffix(".json"))["sha256"])
    with np.load(corpus) as c:
        require(np.array_equal(c["keys"], data[0]), "C keys")
        data[-1]["C"] = c["C"]
    validate(data[-1], len(data[0]))
    source = {k: sha(work/f"features/{k}.npz") for k in ("basic", "corpus")}
    files = []
    for method in NAMES:
        rng = np.random.default_rng(SEED)
        seen = set()
        for f in range(5):
            path = root/"models"/f"{method}_fold{f}.npz"
            meta = path.with_suffix(".json")
            if meta.exists():
                info = sealed(meta)
                require(info["frozen"] == frozen and info["trained_with"] == source, "stale early model")
                verify(path, info["sha256"])
                rng.bit_generator.state = info["rng_state"]
                with np.load(path) as saved:
                    result = dict(saved)
            else:
                now = stamp()
                result, times = fit_fold(data, f, method, rng)
                savez(path, **result)
                seal(meta, dict(frozen=frozen, trained_with=source, sha256=sha(path), timing=times,
                                rng_state=rng.bit_generator.state, fit_started=now, fit_ended=stamp()))
            require(seen.isdisjoint(result["val"]), "duplicate validation")
            seen.update(result["val"])
            files.extend([path, meta, meta.with_suffix(".sha256.json")])
        require(len(seen) == 671, "incomplete OOF")
        print("fitted", method, "folds 5 outer", len(seen), flush=True)
    seal(lock, dict(frozen=frozen, start=start, end=stamp(), trained_with=source, methods=NAMES,
                    implementation=implementation("train.py", "early.py"),
                    artifacts=inventory(root, files)))


def register(work):
    root = work/"early"
    if not (root/"complete.json").exists():
        return
    info = sealed(root/"complete.json")
    require(info["frozen"] == freeze(work) and info["methods"] == NAMES, "early run")
    check_files(root, info["artifacts"])
    check_files(work/"features", {k+".npz": h for k, h in info["trained_with"].items()})
    deps = dict(info["trained_with"], dense=sealed(work/"features/dense.json")["sha256"])
    verify(work/"features/dense.npz", deps["dense"])
    dest = work/"fit/models"
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted((root/"models").glob("*.npz")):
        meta = path.with_suffix(".json")
        attrs = sealed(meta)
        require(attrs["trained_with"] == info["trained_with"], "early dependency mismatch")
        target = dest/path.name
        if not target.exists():
            os.link(path, target)
        verify(target, attrs["sha256"])
        seal(target.with_suffix(".json"), dict(attrs, features=deps, early_metadata=sha(meta)))
    print("Registered unchanged early models", len(NAMES)*5)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        {"prepare": prepare, "register": register}[sys.argv[2]](roots(sys.argv[1])[0])
