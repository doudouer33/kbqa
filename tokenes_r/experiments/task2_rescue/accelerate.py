"""Optional, explicitly authorized FP32 document run. Keep CPU checkpoints separate.

The original lock is immutable. An additional execution manifest binds the new
device, implementation and FP32 validation to the exact original token plan.
All documents used downstream come from one backend, including on resume.
"""
import fcntl
import json
import os
import re
import subprocess
import sys
from time import perf_counter

import numpy as np

from .common import (SRC, check_files, digest, git, implementation, inventory, require, roots,
                     rss, savez, seal, sealed, sha, stamp, verify)
from .config import DOC
from .encode import BATCH, SHARD, content_hash, load_model, validate_shard
from .features import timings
from .preflight import environment


def eligible(selection):
    require(re.fullmatch(r"[0-9]+", selection or "") and
            os.environ.get("CUDA_VISIBLE_DEVICES") == selection, "one authorized local device required")
    require(os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")
            == ":4096:8", "offline deterministic mode")
    cmd = ["nvidia-smi", "-i", selection, "--format=csv,noheader,nounits"]
    name, uuid, used, busy, driver = [v.strip() for v in subprocess.check_output(cmd+[
        "--query-gpu=name,uuid,memory.used,utilization.gpu,driver_version"], text=True).split(",")]
    apps = subprocess.check_output(cmd+["--query-compute-apps=pid"], text=True).strip()
    require(name == "NVIDIA GeForce RTX 4090" and int(used) < 256 and int(busy) == 0 and not apps,
            "selected card unavailable, busy or not the approved device")
    return name, uuid, driver


def validate_plan(work):
    root = work/"bge"
    plan = sealed(root/"plan.json")
    lock = sealed(work/"freeze.json")
    check_files(SRC, lock["implementation"])
    require(lock["spec"]["doc"] == DOC and lock["environment"] == environment(), "settings drift")
    verify(work/"preflight.json", lock["preflight"])
    require(sealed(work/"smoke_fit/complete.json")["frozen"] == sha(work/"freeze.json"), "fit smoke")
    require(sealed(root/"smoke.json")["signature"] == plan["signature"], "plan mismatch")
    verify(root/"tokens.npz", plan["sha256"])
    verify(root/"reference.npz", sealed(root/"smoke.json")["reference"])
    return plan


def forward(model, ids, lengths):
    import torch
    width = int(lengths.max())
    with torch.inference_mode():
        x = torch.as_tensor(ids[:, :width], dtype=torch.long, device="cuda")
        mask = torch.as_tensor(np.arange(width) < lengths[:, None], dtype=torch.long, device="cuda")
        cls = model(input_ids=x, attention_mask=mask).last_hidden_state[:, 0]
        vec = torch.nn.functional.normalize(cls, dim=-1).cpu().numpy()
    require(vec.dtype == np.float32 and np.isfinite(vec).all()
            and np.max(abs(np.linalg.norm(vec, axis=1)-1)) < 1e-5, "invalid CLS")
    return vec


def backend(work, plan):
    name, uuid, driver = eligible(os.environ.get("TASK2_AUTHORIZED_GPU"))
    import torch
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == name and
            str(torch.cuda.get_device_properties(0).uuid) == uuid.removeprefix("GPU-"), "device mismatch")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    require(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
            "TF32 not allowed")
    root = work/"bge/cuda"
    spec = dict(device=name, dtype="float32", tf32=False, deterministic=True, driver=driver,
                cuda=torch.version.cuda, torch=torch.__version__, full_corpus=True,
                frozen=sha(work/"freeze.json"), plan=sha(work/"bge/plan.json"),
                parent=plan["signature"], cpu_reference=sha(work/"bge/reference.npz"),
                implementation=implementation("accelerate.py", "encode.py", "config.py", "features.py"),
                max_error=1e-5, batch_size=BATCH, shard_size=SHARD)
    path = root/"device.json"
    if not path.exists():
        require(not (work/"features/dense.json").exists() and not (work/"bge/complete.json").exists(),
                "another backend has finished")
        seal(path, dict(spec=spec, start=stamp(), git=git()))
    require(sealed(path)["spec"] == spec, "device settings or implementation drift")
    return sha(path)


def run(work):
    root = work/"bge/cuda"
    plan = validate_plan(work)
    signature = backend(work, plan)
    import torch
    t, start = perf_counter(), stamp()
    with np.load(work/"bge/tokens.npz") as data:
        ids, lengths, order = data["ids"], data["lengths"], data["order"]
    with np.load(work/"bge/reference.npz") as ref:
        ix, expected = ref["ix"], ref["vectors"]
    model = load_model().to("cuda")
    require(not model.training and all(p.device.type == "cuda" and p.dtype == torch.float32
            for p in model.parameters()), "eval and FP32")
    warm = forward(model, ids[ix], lengths[ix])
    t0 = perf_counter()
    again = forward(model, ids[ix], lengths[ix])
    elapsed = perf_counter()-t0
    error, repeat = float(abs(warm-expected).max()), float(abs(warm-again).max())
    require(max(error, repeat) < 1e-5, "CPU/CUDA validation")
    check = dict(signature=signature, batch_s=elapsed, cpu_max_abs=error, repeat_max_abs=repeat,
                 start=start, end=stamp(), peak_mib=rss(), batch=len(ix))
    if not (root/"smoke.json").exists():
        seal(root/"smoke.json", check)
    require(sealed(root/"smoke.json")["signature"] == signature, "accelerator smoke")
    print("Validated FP32 backend", check, flush=True)
    count = hits = 0
    for j in range(plan["shards"]):
        ix = order[j*SHARD:(j+1)*SHARD]
        path = root/"shards"/f"{j:05d}.npz"
        if path.exists():
            validate_shard(path, signature, ix)
            hits += len(ix)
            continue
        begin, now = stamp(), perf_counter()
        results, times = [], []
        for i in range(0, len(ix), BATCH):
            sel = ix[i:i+BATCH]
            t0 = perf_counter()
            results.append(forward(model, ids[sel], lengths[sel]))
            times.append(perf_counter()-t0)
        x = np.vstack(results)
        meta = dict(start=begin, end=stamp(), seconds=perf_counter()-now, docs=len(ix),
                    tokens=int(lengths[ix].sum()), times=times, peak_mib=rss(),
                    gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        savez(path, ix=ix, vectors=x, signature=signature, checksum=content_hash(x, ix),
              meta=json.dumps(meta))
        count += len(ix)
        print(stamp(), "shard", j, "docs", count, "cached", hits, "docs/s",
              round(len(ix)/meta["seconds"], 2), "max_len", lengths[ix].max(), flush=True)
    require(count+hits == plan["count"], "CUDA counts")
    if not (root/"finished.json").exists():
        seal(root/"finished.json", dict(signature=signature, start=start, end=stamp(),
                                        seconds=perf_counter()-t, fresh=count, cached=hits))
    print("Finished single-device document run", stamp(), count, hits, flush=True)


if __name__ == "__main__":
    work = roots(sys.argv[1])[0]
    with (work/"bge/cuda.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(work)
