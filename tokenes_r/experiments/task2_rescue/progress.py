"""Show only verified checkpoint counts, without reading test labels or OOF scores."""
from datetime import datetime
import sys

import numpy as np

from .common import require, roots, sealed, sha
from .encode import SHARD, validate_shard


def progress(work):
    for name in ("preflight", "index_check", "smoke_audit/complete", "audit/complete", "p0",
                 "features/basic", "features/corpus", "freeze", "smoke_fit/complete", "bge/plan",
                 "bge/smoke", "early/complete", "bge/cuda/smoke", "bge/cuda/finished", "bge/complete", "features/dense", "fit/complete", "evaluation/complete"):
        path = work/(name+".json")
        if path.is_file():
            rec = sealed(path)
            print(name, rec.get("end", rec.get("timestamp", "sealed")))
    for path in sorted(p for p in (work/"logs").iterdir() if p.name.startswith(("encode-", "cuda-"))):
        print(path, "exit", (path/"exit").read_text().strip() if (path/"exit").exists() else "pending")
    if not (work/"bge/plan.json").exists():
        return
    root = work/"bge"
    plan = sealed(root/"plan.json")
    with np.load(root/"tokens.npz") as data:
        order = data["order"]
    signature = plan["signature"]
    if (root/"cuda/device.json").is_file():
        device = sealed(root/"cuda/device.json")
        require(device["spec"]["parent"] == signature, "CUDA parent plan")
        signature = sha(root/"cuda/device.json")
        print("Using", device["spec"]["device"], "separate CPU validation shards",
              len(list((root/"shards").glob("*.npz"))))
        root = root/"cuda"
    shards = sorted((root/"shards").glob("*.npz"))
    docs, tokens, seconds = 0, 0, 0.
    times = []
    for shard in shards:
        j = int(shard.stem)
        x, info = validate_shard(shard, signature, order[j*SHARD:(j+1)*SHARD])
        require(info["docs"] == len(x), "shard count")
        docs += len(x)
        tokens += info["tokens"]
        seconds += info["seconds"]
        times.append((info["start"], info["end"]))
    print("verified", len(shards), "/", plan["shards"], "shards,", docs, "/", plan["count"],
          "texts,", tokens, "/", plan["tokens"], "non-pad tokens")
    if times:
        first = min(datetime.fromisoformat(t[0]) for t in times)
        last = max(datetime.fromisoformat(t[1]) for t in times)
        wall = (last-first).total_seconds()
        print("last", last.isoformat(), "docs/s", round(docs/wall, 3),
              "worker seconds", round(seconds, 1), "elapsed seconds", round(wall, 1))
        if docs != plan["count"]:
            print("approx remaining hours at current token rate", round((plan["tokens"]/tokens-1)*wall/3600, 2))


if __name__ == "__main__":
    progress(roots(sys.argv[1])[0])
