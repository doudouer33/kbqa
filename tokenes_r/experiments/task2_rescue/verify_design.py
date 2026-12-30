"""Validate source features and fold-level model integrity independently of training."""
import base64
from collections import defaultdict
import csv
from itertools import combinations
from math import exp, fsum, log, sqrt
import re
from statistics import mean, pstdev
import sys
import unicodedata

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from .common import (BATCHES, G1, G2, LC, OLD, POS, SEEDS, check_files, digest, key, require,
                     roots, rows, sealed, sha, unique, verify)
from .config import COLUMNS, GROUPS, LOGIT, REFERENCES, STOP, THRESHOLD


def terms(text):
    tokens = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())
    return [t for t in tokens if (t.isdecimal() or len(t) > 2) and t not in STOP]


def independent_scores(scores):
    raw = list(map(float, scores))
    delta = [a-b for a, b in zip(raw, raw[1:])]
    total = fsum(exp(x-raw[0]) for x in raw)
    entropy = fsum((raw[0]-x+log(total))*exp(x-raw[0])/total for x in raw)
    result = raw+delta+[entropy]
    for k in POS:
        a = raw[:k]
        slope = 0.
        if k > 1:
            design = np.column_stack([np.arange(1, k+1), np.ones(k)])
            slope = np.linalg.lstsq(design, a, rcond=None)[0][0]
        result.extend([mean(a), pstdev(a), slope])
    return np.array(result), np.array([raw[0]]+delta+[entropy])


def independent_corpus(freq, n):
    if not freq:
        return np.zeros(6)
    values = [1+log(n+1)-log(f+1) for f in freq]
    return [len(freq), freq.count(0)/len(freq), mean(values), pstdev(values), min(values), max(values)]


def independent_dense(text, hits, h, q):
    """Re-enumerate each prefix from scratch, with distinct unordered document pairs."""
    question = set(terms(text))
    titles = [set(terms(p["title"])) for p in hits]
    words = [t.union(terms(p["text"])) for p, t in zip(hits, titles)]
    article = [p["article_id"] for p in hits]
    h = h.astype(np.float64)
    q = q.astype(np.float64)
    rel = [float(np.dot(q, v)) for v in h]
    similarity = np.einsum("ai,bi->ab", h, h)
    matched = [question.intersection(doc) for doc in words]
    d, s, last = [], [], 0.
    n = max(1, len(question))
    for k in POS:
        a = sorted(rel[:k], reverse=True)
        d.extend((a[0], mean(a), pstdev(a), a[-1], mean(a[:3]), rel[0]-a[0]))
        coverage = len(set.union(*matched[:k]))/n
        s.extend((len(set.union(*titles[:k]) & question)/n, coverage, coverage-last,
                  coverage-max(map(len, matched[:k]))/n, len(set(article[:k]))/k))
        last = coverage
        pairs = list(combinations(range(k), 2))
        if not pairs:
            s.extend((0., 0., 0.))
            continue
        cross = [(i, j) for i, j in pairs if article[i] != article[j]]
        bridges = sum(bool(matched[i] and matched[j] and
                           (((titles[i] & words[j]) | (titles[j] & words[i])) - question))
                      for i, j in cross)
        s.extend((fsum(similarity[i, j] for i, j in pairs)/len(pairs),
                  fsum(max(similarity[i, j] for j in range(k) if i != j) for i in range(k))/k,
                  bridges/len(cross) if cross else 0.))
    return d, s


def read_blocks(work, full):
    root = work/"features"
    blocks, keys = {}, []
    for name in ("basic", "corpus", "dense") if full else ("basic", "corpus"):
        manifest = sealed(root/f"{name}.json")
        verify(root/f"{name}.npz", manifest["sha256"])
        with np.load(root/f"{name}.npz") as a:
            if not len(keys):
                keys = a["keys"]
            require(np.array_equal(keys, a["keys"]), "feature alignment")
            blocks.update({k: a[k] for k in COLUMNS if k in a})
    return keys, blocks


def vectors(work, text_hash):
    doc = work/"bge"
    verify(doc/"tokens.npz", sealed(doc/"plan.json")["sha256"])
    with np.load(doc/"tokens.npz") as data:
        require(np.array_equal(text_hash, data["hashes"]), "doc text identity")
    meta = sealed(doc/"complete.json")
    check_files(doc, meta["files"])
    h = np.empty((len(text_hash), 1024), dtype=np.float32)
    count = np.zeros(len(h), dtype=int)
    for p in sorted(meta["files"]):
        with np.load(doc/p) as shard:
            ix = shard["ix"]
            np.add.at(count, ix, 1)
            h[ix] = shard["vectors"]
    require((count == 1).all() and np.isfinite(h).all()
            and np.max(abs(np.linalg.norm(h, axis=1)-1)) < 1e-5, "document vector coverage")
    return h


def verify_features(work, full=True):
    keys, blocks = read_blocks(work, full)
    with np.load(work/"features/basic.npz") as basic:
        lookup, text_hash, lengths = [basic[name] for name in ("docs", "text_sha", "length")]
    h = vectors(work, text_hash) if full else None
    freq_file = work/"features/freq.tsv"
    c = sealed(work/"features/corpus.json")
    verify(freq_file, c["freq_sha256"])
    with freq_file.open() as f:
        fields = next(f).split()
        require(fields[2] == "contents" and int(fields[3]) == c["n"], "df field")
        freq = {}
        for line in f:
            code, _, _, *pairs = line.split()
            require(code not in freq, "duplicate df row")
            words = {base64.b64decode(pair.split(":")[0]).decode(): int(pair.split(":")[1])
                     for pair in pairs}
            require(len(words) == len(pairs), "duplicate term")
            freq[code] = list(words.values())
    require(len(freq) == len(keys), "df count")
    errors = {name: 0. for name in blocks}
    n = 0
    for qp, rp, xp in ((OLD, G1, G2), (LC, LC, LC)):
        docs = unique(rows(rp/"bm25/retrieval.jsonl"))
        with np.load(xp/"features.npz") as queries:
            query = queries["x"]
        for pos, r in enumerate(rows(qp/"questions.jsonl")):
            q, text = key(r), r["question"]
            require(q == tuple(keys[n]) and lengths[n] == len(terms(text)), "question identity")
            hits = docs[q]["hits"]
            data = {"Q": query[pos]}
            for i, p in enumerate(hits):
                require(digest(p["title"]+"\n"+p["text"]) == text_hash[lookup[n, i]], "text map")
            data["R"], data["R65"] = independent_scores([p["score"] for p in hits])
            data["C"] = independent_corpus(freq[digest("\0".join(q))], c["n"])
            if full:
                data["D"], data["S"] = independent_dense(text, hits, h[lookup[n]], query[pos])
            for name, expected in data.items():
                err = float(np.max(np.abs(blocks[name][n]-expected)))
                require(err < 1e-10, f"independent {name} feature: {err}")
                errors[name] = max(errors[name], err)
            n += 1
    require(n == 2000 and len(np.unique(lookup)) == len(text_hash) == 124939, "source count")
    print("Verified source and features", n, errors, flush=True)
    return {f"max_{k}_error": v for k, v in errors.items()}


def independent_map(indices, keys, batch, lengths, rng):
    """Regenerate rotations by slicing instead of rolling."""
    groups = defaultdict(list)
    for i in indices:
        groups[keys[i, 0], batch[i]].append(i)
    result = {}
    for name, values in sorted(groups.items()):
        group = sorted(values, key=lambda i: (lengths[i], *keys[i]))
        while group:
            width = len(group) if len(group) <= 11 else 10
            part, group = group[:width], group[width:]
            shift = int(rng.integers(1, len(part))) if len(part) > 1 else 0
            rotated = part[-shift:]+part[:-shift]
            result.update(zip(part, rotated))
    return np.array([result[i] for i in indices])


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_models(work):
    keys, blocks = read_blocks(work, True)
    with np.load(work/"features/basic.npz") as x:
        lengths = x["length"]
    fit = work/"fit"
    meta = sealed(fit/"complete.json")
    check_files(fit, meta["artifacts"])
    frozen = sealed(work/"freeze.json")
    require(sha(work/"freeze.json") == meta["frozen"] and frozen["spec"]["columns"] == COLUMNS,
            "columns and lock")
    labels = unique(csv_rows(work/"audit/labels.csv"))
    rows_in_order = [labels[tuple(k)] for k in keys]
    batch = np.array([x["batch"] for x in rows_in_order])
    fold = np.array([int(x["fold"]) for x in rows_in_order])
    y = np.array([int(x["z"]) if x["z"] else -1 for x in rows_in_order])
    partitions = defaultdict(list)
    for r in csv_rows(fit/"partitions.csv"):
        require(key(r) == tuple(keys[int(r["local_row"])]), "partition join")
        partitions[int(r["fold"]), r["partition"]].append(int(r["local_row"]))
    p = unique(csv_rows(fit/"oof.csv"), lambda r: (r["method"], int(r["seed"]), key(r)))
    checks = dict(model_folds=0, model_replay_fold=0, replay_variants=0, replay_max_p_error=0.,
                  max_stored_p_error=0., confusion_differences=0, max_gradient=0., singletons=0)
    methods = [(name, 42) for name in (*GROUPS, *REFERENCES)]+[("E4-shuffle", s) for s in SEEDS]
    for name, seed in methods:
        rng = np.random.default_rng(seed)
        permuted = name == "E4-shuffle"
        for f in range(5):
            train, val = [np.flatnonzero(m & (y >= 0)) for m in (fold != f, fold == f)]
            require(all(np.array_equal(partitions[f, part], subset)
                        for part, subset in (("train", train), ("val", val))), "frozen split")
            donors = [independent_map(ix, keys, batch, lengths, rng) if permuted else ix for ix in (train, val)]
            name_on_disk = name+"-"+str(seed) if permuted else name
            path = fit/"models"/f"{name_on_disk}_fold{f}.npz"
            with np.load(path) as obj:
                model = dict(obj)
            for ix, donor, part in zip((train, val), donors, ("train", "val")):
                require(np.array_equal(model[part], ix) and np.array_equal(model["donor_"+part], donor)
                        and np.array_equal(np.sort(donor), ix), "mapping")
                if permuted:
                    checks["singletons"] += int((ix == donor).sum())
                    require((keys[ix, 0] == keys[donor, 0]).all() and (batch[ix] == batch[donor]).all(),
                            "donor stratum")
            actual = np.array([float(p[name, seed, tuple(keys[i])]["p"]) for i in val])
            require(np.array_equal(actual, model["p"]), "CSV precision")
            if name in REFERENCES:
                baseline = np.mean(y[train])
                derived = np.full(len(val), baseline)
                if name == "identity":
                    for i, k in enumerate(keys[val, 0]):
                        match = train[keys[train, 0] == k]
                        derived[i] = np.mean(y[match]) if len(match) else baseline
                repeated = derived
            else:
                names = GROUPS["E4" if permuted else name]
                columns = [block+"."+col for block in names for col in COLUMNS[block]]
                require(np.array_equal(columns, model["columns"]), "model feature order")
                matrix = [[], []]
                for block in names:
                    ix = (train, val) if block == "Q" else donors
                    x = blocks[block][ix[0]]
                    mu, sd = x.mean(0), x.std(0, ddof=0)
                    require(np.array_equal(mu, model[block+"_mean"])
                            and np.array_equal(sd, model[block+"_std"]), "training transforms")
                    for parts, ids in zip(matrix, ix):
                        z = (blocks[block][ids]-mu)/np.where(sd < 1e-8, 1., sd)
                        z[:, sd < 1e-8] = 0.
                        parts.append(z/sqrt(len(sd)))
                x, v = (np.concatenate(t, axis=1) for t in matrix)
                coef, intercept = model["coef"][0], model["intercept"][0]
                derived = expit(v @ coef+intercept)
                residual = expit(x @ coef+intercept)-y[train]
                gradient = np.r_[x.T @ residual+coef, residual.sum()]/len(train)
                checks["max_gradient"] = max(checks["max_gradient"], float(abs(gradient).max()))
                if f == 0:
                    again = LogisticRegression(**LOGIT).fit(x, y[train])
                    repeated = again.predict_proba(v)[:, 1]
            checks["max_stored_p_error"] = max(checks["max_stored_p_error"], float(max(abs(derived-actual))))
            if f == 0:
                checks["replay_variants"] += 1
                checks["replay_max_p_error"] = max(checks["replay_max_p_error"], float(max(abs(repeated-actual))))
                mats = [confusion_matrix(y[val], v >= THRESHOLD, labels=[0, 1]) for v in (actual, repeated)]
                checks["confusion_differences"] += int((mats[0] != mats[1]).sum())
            checks["model_folds"] += 1
    require(checks["max_stored_p_error"] < 1e-12 and checks["replay_max_p_error"] < 1e-10
            and checks["confusion_differences"] == 0 and checks["model_folds"] == 145, "replay")
    print("Fold replay", checks, flush=True)
    return checks


if __name__ == "__main__":
    work, _ = roots(sys.argv[1])
    with threadpool_limits(limits=1):
        verify_features(work, full="--basic" not in sys.argv)
        if "--basic" not in sys.argv:
            verify_models(work)
