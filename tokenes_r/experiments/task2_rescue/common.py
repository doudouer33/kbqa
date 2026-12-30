"""Paths, immutable artifacts and experiment constants. Run from repository root."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np

ROOT = Path("tokenes_r")
SRC = ROOT / "experiments/task2_rescue"
PROTOCOL = ROOT / "docs/protocol/TASK2_RESCUE.md"
CACHE = ROOT / "cache"
G1 = CACHE / "g1-tfds-20230601.en-001"
G2 = CACHE / "g2-1216"
OLD = CACHE / "formal-v6-g0-g2-001"
LC = CACHE / "learning_curve-2000"
MAPPING = CACHE / "v6-judge-14b-003/mapping.jsonl"
STRING = G2 / "run1/String.npz"
BATCHES = ("original", "added")
DATASETS = ("nq", "triviaqa", "hotpotqa", "musique", "frames")
GOLD = DATASETS[2:]
K = (0, 1, 2, 4, 8, 16, 32, 64)
POS = K[1:]
SIZES = ((1, 1, 2, 8, 8, 8, 8, 8), (1, 1, 2, 4, 4, 4, 4, 4))
REPS = 2000
SEED = 42
SEEDS = tuple(range(42, 62))
READER = "3936208dab8d785b4618e4e1bb9cc1430883a9332131bb115e2bcf1d2d624d83"
MODEL = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
INDEX = "0ac61d605e0731aabb1b4df27663394a1b2295c719416c6653c4fb0598ef297d"
JAR = "69270ba4d160826953347411ce5d7e205ce363766a9cc72ac9da3b945341af83"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def roots(run):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run), "unsafe run id")
    local = CACHE / "task2_rescue" / run
    public = ROOT / "results/task2_rescue" / run
    require(not local.is_symlink() and not public.is_symlink(), "run symlink")
    return local, public


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def git():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def rss():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def verify(path, expected):
    require(sha(path) == expected, f"SHA-256 mismatch: {path.name}")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as f:
        yield from map(json.loads, f)


def key(row):
    q = row["dataset"], row["split"], row["qid"]
    require(all(type(x) is str and x for x in q), "non-string key")
    return q


def unique(items, by=key):
    result = {}
    for r in items:
        ident = by(r)
        require(ident not in result, f"duplicate: {ident}")
        result[ident] = r
    return result


def same_keys(expected, actual, what):
    a, b = set(expected), set(actual)
    require(a == b, f"{what}: missing {len(a-b)}, extra {len(b-a)}")


@contextmanager
def atomic(path, *, text=False, frozen=False):
    """A completed file is never silently overwritten. Identical replay is allowed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".tmp-", delete=False,
                                     mode="w" if text else "wb",
                                     encoding="utf-8" if text else None) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            if frozen:
                tmp.chmod(0o400)
            try:
                os.link(tmp, path)
            except FileExistsError:
                require(sha(path) == sha(tmp), f"refuse to replace {path}, choose a new run")
        finally:
            tmp.unlink(missing_ok=True)


def save(path, obj, *, frozen=False):
    with atomic(path, text=True, frozen=frozen) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def savez(path, **arrays):
    with atomic(path) as f:
        np.savez(f, **arrays)


def table(path, records):
    data = list(records)
    require(data, f"empty table {path}")
    fields = list(dict.fromkeys(k for rec in data for k in rec))
    with atomic(path, text=True) as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def seal(path, obj):
    save(path, obj, frozen=True)
    save(path.with_suffix(".sha256.json"), {"sha256": sha(path)}, frozen=True)
    return sha(path)


def sealed(path):
    verify(path, read(path.with_suffix(".sha256.json"))["sha256"])
    require(path.stat().st_mode & 0o222 == 0, "writable lock")
    return read(path)


def implementation(*names):
    return {name: sha(SRC / name) for name in ("common.py", *names)}


def inventory(root, paths):
    return {str(p.relative_to(root)): sha(p) for p in paths}


def check_files(root, hashes):
    for name, h in hashes.items():
        verify(root / name, h)
