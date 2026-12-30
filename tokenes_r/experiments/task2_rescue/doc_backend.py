"""Assemble a single device's verified shards and apply the frozen D/S functions."""
from time import perf_counter
import sys

import numpy as np

from . import features
from .common import (SRC, check_files, implementation, inventory, require, roots, rss, savez, seal,
                     sealed, sha, stamp, verify)
from .encode import BATCH, SHARD, load_plan, validate_shard


def check_device(work):
    """Verify a CUDA run from any CPU host, without querying a GPU."""
    root = work/"bge"
    gpu = root/"cuda"
    plan, data = load_plan(work)
    data.close()
    spec = sealed(gpu/"device.json")["spec"]
    check_files(SRC, spec["implementation"])
    require(spec["parent"] == plan["signature"] and spec["plan"] == sha(root/"plan.json") and
            spec["frozen"] == sha(work/"freeze.json") and spec["cpu_reference"] == sha(root/"reference.npz")
            and spec["dtype"] == "float32" and spec["full_corpus"] and spec["deterministic"] and
            not spec["tf32"] and spec["shard_size"] == SHARD and spec["batch_size"] == BATCH and
            spec["max_error"] == 1e-5, "different encoder or plan")
    signature = sha(gpu/"device.json")
    smoke = sealed(gpu/"smoke.json")
    done = sealed(gpu/"finished.json")
    require(smoke["signature"] == done["signature"] == signature and
            max(smoke["cpu_max_abs"], smoke["repeat_max_abs"]) < spec["max_error"] and
            done["fresh"]+done["cached"] == plan["count"], "document run incomplete")
    return plan, spec, signature


def collect(work, hashes):
    root = work/"bge"
    plan, spec, signature = check_device(work)
    with np.load(root/"tokens.npz") as data:
        require(np.array_equal(data["hashes"], hashes), "text identities")
        order, lengths = data["order"], data["lengths"]
    require(np.array_equal(np.sort(order), np.arange(len(hashes))), "shard coverage")
    out = np.empty((len(hashes), 1024), dtype=np.float32)
    gpu, cpu, paths, controls = [], [], [], []
    err = 0.
    for j in range(plan["shards"]):
        ix = order[j*SHARD:(j+1)*SHARD]
        path = root/"cuda/shards"/f"{j:05d}.npz"
        x, block = validate_shard(path, signature, ix)
        require(block["tokens"] == lengths[ix].sum() and block["docs"] == len(ix), "shard stats")
        out[ix] = x
        gpu.append(block)
        paths.append(path)
        # Old CPU outputs are used exclusively for numerical validation and cost accounting.
        reference = root/"shards"/path.name
        if reference.exists():
            other, recorded = validate_shard(reference, plan["signature"], ix)
            err = max(err, float(abs(x-other).max()))
            cpu.append(recorded)
            controls.append(reference)
    with np.load(root/"reference.npz") as ref:
        fixed = float(abs(out[ref["ix"]]-ref["vectors"]).max())
    require(fixed < spec["max_error"] and sum(m["tokens"] for m in gpu) == plan["tokens"],
            "fixed input or token count")

    def stats(blocks):
        times = [s for m in blocks for s in m["times"]]
        return dict(start=min(m["start"] for m in blocks), end=max(m["end"] for m in blocks),
                    docs=sum(m["docs"] for m in blocks), peak_mib=max(m["peak_mib"] for m in blocks),
                    batches=features.timings(sum(times), times))
    info = dict(**stats(gpu), device=spec["device"], signature=signature, workers=1, threads=[1],
                max_abs=fixed, files=inventory(root, paths),
                gpu_allocated_mib=max(m["gpu_allocated_mib"] for m in gpu),
                gpu_reserved_mib=max(m["gpu_reserved_mib"] for m in gpu))
    if cpu:
        info["cpu_partial"] = dict(**stats(cpu), max_abs=err, files=inventory(root, controls),
                                   workers=len({m["rank"] for m in cpu}),
                                   threads=sorted({m["threads"] for m in cpu}))
    require(info["docs"] == plan["count"] and len(paths) == plan["shards"], "unique corpus")
    seal(root/"complete.json", info)
    print("CUDA docs", len(out), "fixed max abs", fixed, "CPU partial",
          sum(s["docs"] for s in cpu), "max abs", err, flush=True)
    return out


def dense(work):
    if not (work/"bge/cuda/device.json").is_file():
        return features.dense(work)
    root = work/"features"
    lock = root/"dense.json"
    code = implementation("config.py", "features.py", "encode.py", "accelerate.py", "doc_backend.py")
    if lock.exists():
        info = sealed(lock)
        require(info["implementation"] == code and info["documents"] == sha(work/"bge/complete.json"),
                "dense dependencies")
        check_device(work)
        check_files(work/"bge", sealed(work/"bge/complete.json")["files"])
        verify(root/"dense.npz", info["sha256"])
        return
    start = stamp()
    items, q, _, _ = features.sources(work)
    with np.load(root/"basic.npz") as basic:
        require(np.array_equal(basic["keys"], list(items)) and np.array_equal(basic["Q"], q), "dense keys")
        h, lookup = collect(work, basic["text_sha"]), basic["docs"]
    d, s, dt, st = [], [], [], []
    for i, (text, passages) in enumerate(items.values()):
        vectors = h[lookup[i]].astype(np.float64)
        t = perf_counter()
        d.append(features.semantic(q[i], vectors))
        dt.append(perf_counter()-t)
        t = perf_counter()
        s.append(features.structure(text, passages, vectors))
        st.append(perf_counter()-t)
    blocks = dict(D=np.array(d), S=np.array(s))
    features.validate(blocks, len(items))
    path = root/"dense.npz"
    savez(path, keys=np.array(list(items)), **blocks)
    seal(lock, dict(implementation=code, documents=sha(work/"bge/complete.json"),
                    sha256=sha(path), start=start, end=stamp(), peak_mib=rss(),
                    D=features.timings(sum(dt), dt), S=features.timings(sum(st), st)))


if __name__ == "__main__":
    dense(roots(sys.argv[1])[0])
