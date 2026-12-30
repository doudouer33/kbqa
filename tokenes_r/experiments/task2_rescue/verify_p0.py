"""Independent reconstruction from the two terminal exports and older aggregate contracts."""
import csv
from collections import Counter
from pathlib import Path
import sys
import tempfile

import numpy as np
import ujson

from .common import (K, LC, OLD, ROOT, STRING, check_files, key, require, roots, sealed)

RESULTS = ROOT/"results"


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def outcome_audit(work):
    """Neither the P0 tensors nor P0's label code are needed to derive these outcomes."""
    raw = {}
    direct = {}
    history = {}
    for b, (source, path) in enumerate([(OLD, STRING), (LC/"reader", LC/"labels.npz")]):
        with np.load(path) as ref:
            historical = {tuple(k): int(v) for k, v in zip(ref["keys"], ref["singleA"], strict=True)}
        require(len(historical) == 1000 and set(history).isdisjoint(historical), "historical keys")
        history.update(historical)
        with (source/"predictions.jsonl").open("rb") as f:
            for line in f:
                r = ujson.loads(line)
                ident = r["dataset"], r["split"], r["qid"]
                require(ident in historical and r["reader"] == "14b", "unexpected Reader key")
                obs = ident, r["k"], r["order_id"]
                require(obs not in raw and r["acc"] in (0, 1), "duplicate or missing acc")
                raw[obs] = r["acc"]
                if r["order_id"] == 0:
                    require(r["original_ranks"] == list(range(1, r["k"]+1)), "prefix")
                    direct[ident, r["k"]] = (r["acc"], r["input_tokens"], r["output_tokens"])
    require(len(raw) == 68000 and len(direct) == 16000, "terminal coverage")
    labels = csv_rows(work/"audit/labels.csv")
    require(len(labels) == 2000 and {key(r) for r in labels} == set(history), "label keys")
    bank = {}
    for row in labels:
        q = key(row)
        positive = [k for k in K[1:] if direct[q, k][0] == 1]
        closed = direct[q, 0][0]
        require(int(row["closed"]) == closed and row["mask"] ==
                "".join(str(int(k in positive)) for k in K[1:]) and
                int(row["successes"]) == len(positive) and
                row["first"] == (str(positive[0]) if positive else ""), "original labels")
        require(history[q] == (K.index(positive[0]) if positive and not closed else 0), "first success")
        require((history[q] > 0) == (not closed and bool(positive)), "historical singleA")
        a = any(raw[q, k, o] for k in K[1:] for o in range(min(k, 4)))
        b = None
        if row["batch"] == "original":
            b = any(raw[q, k, o] for k in K[1:] for o in (range(4, 8) if k >= 4 else range(k)))
        for name, target in [("z", bool(positive)), ("z_a", a), ("z_b", b)]:
            require(row[name] == ("" if closed or target is None else str(int(target))), name)
        bank[q] = row
    for r in csv_rows(RESULTS/"learning_curve/labels.csv"):
        b, d = ("original" if r["pool"] == "original" else "added"), r["subset"]
        selected = [k for k, v in bank.items() if v["batch"] == b and (d == "all" or k[0] == d
                    or d == "expandable" and k[0] != "frames")]
        require(len(selected) == int(r["count"]), "learning curve denominator")
        if r["label"] == "singleA":
            counts = Counter(history[k] for k in selected)
            require(all(int(r[f"k{k}"]) == counts[j] for j, k in enumerate(K)), "singleA histogram")
        else:
            label = "z_"+r["label"].lower()
            require(sum(bank[q][label] == "1" for q in selected) == len(selected)-int(r["k0"]),
                    "A/B historical counts")
    for r in csv_rows(RESULTS/"sensitivity_weighting/distribution.csv"):
        if r["field"] != "kind" or r["value"] not in ("A", "D"):
            continue
        pool, d = r["pool"], r["dataset"]
        name = {"original": "z", "train": "z_a", "validation": "z_b"}[pool]
        count = sum(row[name] == str(int(r["value"] == "D")) for q, row in bank.items()
                    if (pool == "train" or row["batch"] == "original") and (d == "all" or d == q[0]))
        require(count == int(r["count"]), "historical conditional distribution")
    # Historical header B,A,B,C,D reuses B for both the row label and a category.
    with (RESULTS/"multitask/transition.csv").open() as f:
        header, *transition = csv.reader(f)
    require(header == ["B", "A", "B", "C", "D"] and [r[0] for r in transition] == header[1:],
            "transition axes")
    for i, j in np.ndindex(2, 2):
        require(sum(r["z_b"] == str(i) and r["z"] == str(j) for r in labels) ==
                int(transition[3*i][1+3*j]), "B vs Z")
    for r in csv_rows(RESULTS/"multitask/metrics_mean.csv"):
        if r["model"] not in {f"k{k}" for k in K}:
            continue
        d, k = r["dataset"], int(r["model"][1:])
        selected = [q for q, row in bank.items() if row["batch"] == "original" and d in ("all", q[0])]
        matrix = np.array([direct[q, k] for q in selected])
        closed = np.array([direct[q, 0][0] for q in selected])
        require(np.allclose(matrix.mean(0), [float(r[s]) for s in ("acc", "input", "output")],
                            rtol=0, atol=1e-10), "fixed-k means")
        require((matrix[:, 0] > closed).sum() == float(r["gain"]) and
                (matrix[:, 0] < closed).sum() == float(r["harm"]), "fixed-k transitions")
    print("Independent check: 16000 originals, 68000 slots, 2000 singleA/conditional labels and history")
    return bank


def verify_tables(work, out):
    from .p0 import summarize_tables
    info = sealed(work/"p0.json")
    check_files(out, info["artifacts"])
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        names = summarize_tables(work, Path(tmp))
        require(set(info["artifacts"]) == {name+".csv" for name in names}, "summary table set")
        check_files(Path(tmp), info["artifacts"])
    for name in names:
        for r in csv_rows(out/f"{name}.csv"):
            if name == "audit":
                require(int(r["expected"]) == int(r["observed"]) and int(r["missing"]) == 0, "audit")
                continue
            require(int(r["valid"])+int(r["invalid"]) == 2000, "interval coverage")
            n = int(r["denominator"])
            if n == 0:
                require(r["value"] == r["low"] == r["high"] == "NA", "NA denominator")
            else:
                require(abs(float(r["value"]) - float(r["numerator"])/n) < 1e-12, "point ratio")
    print("P0 regenerated", len(names), "tables; byte-identical")


if __name__ == "__main__":
    work, out = roots(sys.argv[1])
    outcome_audit(work)
    verify_tables(work, out)
