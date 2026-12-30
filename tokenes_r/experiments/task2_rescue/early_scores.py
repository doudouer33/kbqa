"""Publish no additional predictions. Evaluate finished variants with the frozen stats."""
import csv
import sys

import numpy as np

from .common import check_files, key, require, roots, sealed, sha, table
from .early import NAMES
from .stats import interval, weights, within
from .verify_metrics import explicit_pairs


def score(work):
    early = work/"early"
    meta = sealed(early/"complete.json")
    require(meta["frozen"] == sha(work/"freeze.json"), "freeze")
    check_files(early, meta["artifacts"])
    with (work/"audit/labels.csv").open() as f:
        labels = list(csv.DictReader(f))
    ix = np.array(sorted([i for i, r in enumerate(labels) if r["closed"] == "0" and
                          r["batch"] == "original"], key=lambda i: key(labels[i])))
    y = np.array([int(labels[i]["z"]) for i in ix])
    fold = np.array([int(labels[i]["fold"]) for i in ix])
    ds = np.array([labels[i]["dataset"] for i in ix])
    require(len(ix) == 671 and y.sum() == 210, "conditional sample")
    predictions = {}
    for method in NAMES:
        p = np.full(len(labels), np.nan)
        for f in range(5):
            with np.load(early/"models"/f"{method}_fold{f}.npz") as model:
                require(np.array_equal(np.sort(ix[fold == f]), model["val"]), "fold keys")
                p[model["val"]] = model["p"]
        require(np.isfinite(p).sum() == len(ix) and np.isfinite(p[ix]).all(), "outer coverage")
        predictions[method] = p[ix]
    w = weights(ds, fold, y)
    values = {m: within(y, p, ds, fold, w)[0] for m, p in predictions.items()}
    independent, _ = explicit_pairs(ds, fold, y, predictions, w.astype(np.int64))
    require(np.allclose(np.column_stack(list(values.values())), independent["all"], atol=1e-14,
                        rtol=0), "independent pair agreement")
    declared = sealed(work/"freeze.json")["spec"]["contrasts"]
    entries = [dict(left=m, right="", **interval(v)) for m, v in values.items()]
    entries.extend(dict(left=a, right=b, **interval(values[a]-values[b])) for a, b in declared
                   if a in values and b in values)
    table(early/"within.csv", entries)
    return entries


if __name__ == "__main__":
    print(*score(roots(sys.argv[1])[0]), sep="\n")
