"""Validate v1 artifacts, rebuild only order covariates and seal disjoint stores."""
import sys

import numpy as np

from ...routing.ordinal import folds
from ..task2_rescue.common import (DATASETS, K, POS, LC, OLD, STRING, check_files, require,
                                   save, savez, sealed, sha, verify)
from ..task2_rescue.features import documents, sources, validate
from ..task2_rescue.stats import weights
from .common import CFG, MTL, N, P1, SLOTS, Stage, paths, read_npz, sorted_indices
from .positions import position_arrays


def observations():
    audit = sealed(P1/"audit/complete.json")
    check_files(P1/"audit", audit["artifacts"])
    verify(P1/"audit/slots.npz", CFG["slots"])
    d = read_npz(P1/"audit/slots.npz", ("keys", "batch", "fold", "y", "ranks", "inp", "out", "status"))
    keys, fold, batch, y = (d[s] for s in ("keys", "fold", "batch", "y"))
    ds = keys[:, 0]
    require(len(set(map(tuple, keys))) == 2*N and np.array_equal(batch, np.arange(2*N) >= N)
            and np.all(fold[N:] == -1) and np.array_equal(fold[:N], folds(ds[:N])), "P1 split")
    require(all(np.sum((fold == f) & (ds == group)) == 40 for group in DATASETS
                for f in range(5)), "outer sizes")
    for start, sizes in ((0, [1, 1, 2]+[8]*5), (N, [1, 1, 2]+[4]*5)):
        sl = slice(start, start+N)
        for j, (k, size) in enumerate(zip(K, sizes)):
            target = np.arange(1, k+1)
            r = d["ranks"][sl, j, :size, :k]
            require(np.all(r[:, 0] == target) and np.all(np.sort(r, -1) == target)
                    and all(np.any(r[:, a] != r[:, b], -1).all()
                            for a in range(size) for b in range(a)), "rank/prefix")
            require(np.isin(y[sl, j, :size], [0, 1]).all() and (y[sl, j, size:] == -1).all()
                    and (d["inp"][sl, j, :size] > 0).all() and (d["out"][sl, j, :size] > 0).all(),
                    "invalid/missing observations")
    require((y >= 0).sum() == 68000 and (y[:, :, 0] >= 0).sum() == 16000
            and np.array_equal(d["status"] >= 0, y >= 0)
            and np.array_equal(np.bincount(d["status"][y >= 0]), [67945, 13, 42])
            and (y[d["status"] > 0] == 0).all(), "terminal count")
    ref = read_npz(STRING, ("keys", "fold", "acc", "tokens", "singleA"))
    new = read_npz(LC/"labels.npz", ("keys", "singleA"))
    for offset, cache in ((0, ref), (N, new)):
        require(np.array_equal(keys[offset:offset+N], cache["keys"]), "historical keys")
    orig = y[:, :, 0]
    closed = orig[:, 0]
    z = np.where(closed == 0, orig[:, 1:].max(1), -1)
    require(np.array_equal(fold[:N], ref["fold"]) and np.array_equal(orig[:N], ref["acc"])
            and np.array_equal(d["inp"][:N, :, 0], ref["tokens"])
            and np.array_equal(z == 1, np.r_[ref["singleA"], new["singleA"]] > 0), "historical targets")
    require(np.array_equal(np.bincount(z[:N]+1), [329, 461, 210])
            and np.array_equal(np.bincount(z[N:]+1), [386, 398, 216]), "eligible and Z")
    ya = y[:, 1:, :4]
    require(np.all((ya >= 0).sum(2) == SLOTS) and np.all((ya >= 0).sum((1, 2)) == 23),
            "valid A observations")
    p2 = sorted_indices(keys, (fold >= 0) & (closed == 0))
    p3 = np.arange(N)
    w2 = weights(ds[p2], fold[p2], z[p2])
    w3 = weights(ds[p3], fold[p3])
    old = read_npz(P1/"evaluation/draws.npz")
    require(np.array_equal(keys[p2], old["keys"]) and np.array_equal(w2, old["multiplicities"]),
            "P1 draw identity")
    a = dict(keys=keys, fold=fold, closed=closed, z=z, ya=ya)
    lookup = dict(keys=keys[:N], fold=fold[:N], acc=orig[:N], inp=d["inp"][:N, :, 0],
                  out=d["out"][:N, :, 0], status=d["status"][:N, :, 0])
    return a, lookup, d["ranks"], y[:N, 3:, 4:], dict(ix=p2, w2=w2, w3=w3), d["inp"][:, :, 0]


def semantic(basic, dense):
    """Read already encoded shards, never call a model or tokenizer."""
    root = P1/"bge"
    meta = sealed(root/"complete.json")
    require(sha(root/"complete.json") == sealed(P1/"features/dense.json")["documents"]
            and meta["docs"] == 124939 and len(meta["files"]) == 489, "P1 BGE provenance")
    verify(root/"tokens.npz", sealed(root/"plan.json")["sha256"])
    t = read_npz(root/"tokens.npz", ("order", "lengths", "hashes"))
    require(np.array_equal(t["hashes"], basic["text_sha"]) and
            np.array_equal(np.sort(t["order"]), np.arange(meta["docs"])), "vector plan")
    vectors = np.empty((meta["docs"], 1024), np.float32)
    for j, (name, digest) in enumerate(sorted(meta["files"].items())):
        require(name == f"cuda/shards/{j:05d}.npz", "must use complete P1 bank")
        verify(root/name, digest)
        part = read_npz(root/name, ("ix", "vectors", "signature"))
        ix = part["ix"]
        require(str(part["signature"]) == meta["signature"] and
                np.array_equal(ix, t["order"][256*j:256*(j+1)]) and
                np.allclose(np.linalg.norm(part["vectors"], axis=1), 1, atol=1e-5), "shard")
        vectors[ix] = part["vectors"]
    cosine = np.stack([vectors[ix].astype(float) @ q
                       for ix, q in zip(basic["docs"], basic["Q"], strict=True)])
    for j, k in enumerate(POS):
        a = cosine[:, :k]
        computed = np.column_stack((a.max(1), a.mean(1), a.std(1), a.min(1),
                                    np.sort(a)[:, -3:].mean(1), a[:, 0]-a.max(1)))
        require(np.allclose(computed, dense["D"][:, j*6:j*6+6], atol=1e-12, rtol=0), "D mismatch")
    return cosine, t["lengths"][basic["docs"]]


def prepare(root):
    verify(P1/"freeze.json", CFG["p1_lock"])
    pf = sealed(P1/"preflight.json")
    source = {item["path"]: item["sha256"] for item in pf["files"]}
    hashes = {}
    for path in (STRING, LC/"labels.npz", OLD/"predictions.jsonl", LC/"reader/predictions.jsonl"):
        verify(path, source[str(path)])
        hashes[str(path)] = source[str(path)]
    for p in (P1/"freeze.json", P1/"audit/complete.json", P1/"features/basic.json",
              P1/"features/dense.json", P1/"bge/complete.json", P1/"evaluation/draws.npz",
              LC/"oof.npz", MTL/"config.json", MTL/"predictions.csv"):
        hashes[str(p)] = sha(p)
    for name in ("basic", "dense"):
        path = P1/f"features/{name}.npz"
        verify(path, CFG[name])
        require(CFG[name] == sealed(path.with_suffix(".json"))["sha256"], "feature manifest")
    stage = Stage(root, "input", ["prepare", "positions"], hashes)
    if stage.cached:
        return
    a, lookup, ranks, yb, boot, cost = observations()
    print("audit", len(a["keys"]), "questions, 68000 observations", cost[:N].mean(0), flush=True)
    basic = read_npz(P1/"features/basic.npz")
    dense = read_npz(P1/"features/dense.npz")
    items, q, lengths, _ = sources(P1)
    texts, docs = documents(items)
    require(all(np.array_equal(a["keys"], v) for v in (basic["keys"], dense["keys"], list(items)))
            and np.array_equal(basic["Q"], q) and np.array_equal(basic["length"], lengths)
            and np.array_equal(list(texts), basic["text_sha"])
            and np.array_equal(docs, basic["docs"]), "passage and question alignment")
    del texts
    blocks = {s: (basic if s in ("Q", "R") else dense)[s] for s in CFG["blocks"]}
    validate(blocks, len(items))
    cosine, doc_length = semantic(basic, dense)
    x, xb, maps = position_arrays(items, cosine, doc_length, ranks)
    dest = root/"input"
    # Separate physically, so no high-k B or output cost is available to the fits.
    files = {"train": dict(**a, **blocks, length=lengths, positions=x),
             "lookup": lookup, "cost": dict(inp=cost),
             "diagnostic": dict(yb=yb, positions=xb),
             "draws": boot, "position_audit": dict(maps=maps, cosine=cosine, lengths=doc_length)}
    for name, arrays in files.items():
        savez(dest/f"{name}.npz", **arrays)
    save(dest/"config.json", CFG, frozen=True)
    stage.finish([dest/f"{name}.npz" for name in files]+[dest/"config.json"],
                 observations=68000, questions=2000, original=16000, d_shards=489,
                 documents=124939, new_encodings=0, cost=cost[:N].mean(0).tolist())


if __name__ == "__main__":
    prepare(paths(sys.argv[1])[0])
