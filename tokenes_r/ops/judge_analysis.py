"""Paired question-level bootstrap, order flips and reproducible blind review."""
import csv
import json
import random
from collections import Counter, defaultdict

import numpy as np

from .judge_inputs import DATASETS, GRID, encode, require

SEED = 42
REPS = 1000
CELLS = ("00", "01", "10", "11")
NAMES = dict(zip(DATASETS, ("NQ", "TriviaQA", "HotpotQA", "MuSiQue", "FRAMES-dev")))


def cell(r):
    return f'{r["string_acc"]}{r["semantic_acc"]}'


def ratio(n, d):
    return n/d if d else None


def summarize(rows, k, draws):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["qid"]].append(r)
    require(len(grouped) == draws.shape[1] and len(set(map(len, grouped.values()))) == 1,
            "unbalanced clusters")
    delta = np.array([np.mean([r["semantic_acc"]-r["string_acc"] for r in grouped[q]])
                      for q in sorted(grouped)])
    lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
    counts = Counter(map(cell, rows))
    n = len(rows)
    stats = dict(n=n, questions=len(grouped),
                 **{f: sum(r[f] for r in rows)/n for f in ("string_acc", "semantic_acc", "em", "f1", "reader_tokens")},
                 delta=(counts["01"]-counts["10"])/n, ci_low=float(lo), ci_high=float(hi),
                 **{"n"+c: counts[c] for c in CELLS},
                 share01=counts["01"]/n, share10=counts["10"]/n,
                 given0=ratio(counts["01"], counts["00"]+counts["01"]),
                 given1=ratio(counts["10"], counts["10"]+counts["11"]),
                 format_error=sum(r["status"] == "format_error" for r in rows),
                 truncated=sum(r["status"] == "truncated" for r in rows))
    if k in GRID and GRID[k] > 1 and n > len(grouped):
        for field in ("string_acc", "semantic_acc"):
            flips = sum(len({r[field] for r in group}) == 2 for group in grouped.values())
            stats[field+"_flips"] = flips
            stats[field+"_flip_rate"] = flips/len(grouped)
    return stats


def summarize_dataset(dataset, rows):
    draws = np.random.default_rng(SEED).integers(200, size=(REPS, 200))
    for scope, group in (("all_orders", rows), ("bm25", [r for r in rows if not r["order_id"]])):
        for k in (*GRID, "all"):
            subset = group if k == "all" else [r for r in group if r["k"] == k]
            yield dict(dataset=dataset, scope=scope, k=k, **summarize(subset, k, draws))


def sample(rows):
    """Match slots to distinct qids, then relax only the verdict stratum when scarce."""
    rng = random.Random(SEED)
    pool = [r for r in rows if r["status"] == "ok"]
    rng.shuffle(pool)
    strata = defaultdict(dict)
    for r in pool:
        for c in (cell(r), "*"):
            strata[r["k"], c].setdefault(r["qid"], r)
    slots = [(k, c) for k in GRID for c in CELLS for _ in range(3)] + list(zip(GRID, CELLS))
    owner, picked = {}, {}

    def augment(i, visited):
        for q, r in strata[slots[i]].items():
            if q in visited:
                continue
            visited.add(q)
            if q not in owner or augment(owner[q], visited):
                owner[q], picked[i] = i, r
                return True
        return False

    for i in sorted(range(len(slots)), key=lambda j: len(strata[slots[j]])):
        augment(i, set())
    for i, (k, _) in enumerate(slots):
        if i not in picked:
            slots[i] = (k, "*")
            require(augment(i, set()), "cannot sample distinct questions")
    require(len(owner) == len(picked) == 100, "blind sample size")
    return [picked[i] for i in range(100)]


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fields(req, uid):
    return json.loads(req[uid]["messages"][1]["content"])


def blind(out, groups, req):
    rng = random.Random(SEED)
    selected = [r for d in DATASETS for r in sample(groups[d])]
    rng.shuffle(selected)
    manifest, forms = [], []
    for i, r in enumerate(selected):
        bid = f"J{i+1:03d}"
        manifest.append(dict(blind_id=bid, **r))
        forms.append(dict(blind_id=bid, **fields(req, r["judge_id"]), human_score=None, notes=""))
    # Never overwrite a reviewer's working copy, even when regenerating reports.
    for name, data in [("sample_manifest", manifest), ("reviewer_a", forms),
                       ("reviewer_b", forms), ("adjudication", forms)]:
        path = out / (name + ".jsonl")
        text = "".join(encode(r)+"\n" for r in data)
        if path.exists():
            require(path.read_text() == text, f"existing review or sample differs: {path}")
        else:
            with path.open("x") as f:
                f.write(text)
    return manifest


def examples(groups, req):
    for d in DATASETS:
        for k in GRID:
            for c in ("01", "10"):
                rows = [r for r in groups[d] if r["k"] == k and cell(r) == c]
                if rows:
                    freq = Counter(r["judge_id"] for r in rows)
                    uid = min(freq, key=lambda u: (-freq[u], u))
                    r = min((r for r in rows if r["judge_id"] == uid), key=lambda r: r["order_id"])
                    yield dict(direction=c, frequency=freq[uid], **r, **fields(req, uid))
