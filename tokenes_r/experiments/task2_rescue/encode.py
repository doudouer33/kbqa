"""CPU FP32 BGE-M3. Tokenize once, then bucket and atomically checkpoint CLS shards."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import (check_files, digest, implementation, inventory, require, roots, rss, save,
                     savez, seal, sealed, sha, stamp, verify)
from .config import DOC
from .features import sources, documents, timings
from .preflight import encoder, environment

BATCH, SHARD, LIMIT = (DOC[name] for name in ("batch_size", "shard_size", "max_length"))


def identity(work):
    lock = sealed(work/"freeze.json")
    source = implementation("config.py", "encode.py", "features.py")
    require(all(lock["implementation"][k] == h for k, h in source.items())
            and lock["environment"] == environment() and lock["spec"]["doc"] == DOC, "encoder identity")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("HF_HUB_OFFLINE") == "1",
            "offline CPU only")
    require(sealed(work/"smoke_fit/complete.json")["frozen"] == sha(work/"freeze.json"), "fit smoke")
    return digest(json.dumps(dict(model=sealed(work/"preflight.json")["encoder"], source=source,
                                  basic=lock["basic"], config=DOC, environment=environment()),
                             sort_keys=True))


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["BGE_MODEL"], local_files_only=True)
    tok.truncation_side = "right"
    require(tok.pad_token_id == 1 and tok.padding_side == "right", "tokenizer padding")
    return tok


def prepare(work):
    root = work/"bge"
    lock, path = root/"plan.json", root/"tokens.npz"
    signature = identity(work)
    if lock.exists():
        meta = sealed(lock)
        require(meta["signature"] == signature, "plan mismatch")
        verify(path, meta["sha256"])
        return
    start, clock = stamp(), perf_counter()
    encoder()
    items, *_ = sources(work)
    texts, lookup = documents(items)
    hashes = np.array(list(texts))
    with np.load(work/"features/basic.npz") as data:
        require(np.array_equal(lookup, data["docs"]) and np.array_equal(hashes, data["text_sha"]),
                "passage content mismatch")
    tok = tokenizer()
    values = list(texts.values())
    ids = np.full((len(texts), LIMIT), tok.pad_token_id, dtype=np.int32)
    lengths = np.zeros(len(texts), dtype=np.int32)
    times = []
    for offset in range(0, len(texts), 256):
        part = values[offset:offset+256]
        t = perf_counter()
        batch = tok(part, add_special_tokens=True, padding=False, truncation=False,
                    return_attention_mask=False)["input_ids"]
        for i, seq in enumerate(batch, offset):
            lengths[i] = len(seq)
            if len(seq) > LIMIT:
                clipped = tok(values[i], add_special_tokens=True, truncation=True,
                              max_length=LIMIT)["input_ids"]
                require(clipped == seq[:LIMIT-1]+[tok.eos_token_id], "right truncation")
                seq = clipped
            require(seq[0] == tok.bos_token_id and seq[-1] == tok.eos_token_id, "special tokens")
            ids[i, :len(seq)] = seq
        times.append(perf_counter()-t)
        if offset % 16384 == 0:
            print("tokenized", offset+len(part), flush=True)
    clipped = np.minimum(lengths, LIMIT)
    order = np.lexsort((hashes, clipped))
    savez(path, ids=ids, lengths=clipped, order=order, hashes=hashes)
    obj = dict(signature=signature, sha256=sha(path), count=len(texts), tokens=int(clipped.sum()),
               max_before=int(lengths.max()), trunc_unique=int((lengths > LIMIT).sum()),
               trunc_positions=int((lengths[lookup] > LIMIT).sum()), start=start, end=stamp(),
               peak_mib=rss(), tokenizer=timings(sum(times), times), total_s=perf_counter()-clock,
               shards=(len(texts)+SHARD-1)//SHARD)
    seal(lock, obj)
    print("BGE plan", obj, flush=True)


def load_plan(work):
    root = work/"bge"
    info = sealed(root/"plan.json")
    require(info["signature"] == identity(work), "encoder implementation mismatch")
    verify(root/"tokens.npz", info["sha256"])
    return info, np.load(root/"tokens.npz")


def load_model():
    import torch
    from transformers import AutoModel
    encoder()
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = AutoModel.from_pretrained(os.environ["BGE_MODEL"], local_files_only=True).cpu().eval()
    require(all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters())
            and not model.training, "model precision")
    model.requires_grad_(False)
    return model


def forward(model, ids, lengths):
    import torch
    with torch.inference_mode():
        width = int(lengths.max())
        mask = np.arange(width) < lengths[:, None]
        inputs = torch.as_tensor(ids[:, :width], dtype=torch.long)
        attention = torch.as_tensor(mask, dtype=torch.long)
        cls = model(input_ids=inputs, attention_mask=attention).last_hidden_state[:, 0]
        vectors = torch.nn.functional.normalize(cls, dim=-1).numpy()
    require(vectors.dtype == np.float32 and np.isfinite(vectors).all()
            and np.max(np.abs(np.linalg.norm(vectors, axis=1)-1)) < 1e-5, "CLS")
    return vectors


def smoke(work):
    """Repeat a fixed batch and compare both legacy query banks with the same frozen model."""
    import torch
    root = work/"bge"
    info, plan = load_plan(work)
    path = root/"smoke.json"
    if path.exists():
        require(sealed(path)["signature"] == info["signature"], "smoke signature")
        return
    start, t = stamp(), perf_counter()
    model, tok = load_model(), tokenizer()
    items, q, *_ = sources(work)
    questions = [r[0] for r in items.values()]
    errors = []
    for offset in (0, 1000):
        with torch.inference_mode():
            batch = tok(questions[offset:offset+16], padding=True, return_tensors="pt")
            cls = model(**batch).last_hidden_state[:, 0]
            x = torch.nn.functional.normalize(cls, dim=-1).numpy()
        errors.append(float(np.max(abs(x-q[offset:offset+16]))))
    ix = np.arange(BATCH)
    ids, lengths = plan["ids"][ix], plan["lengths"][ix]
    warm = forward(model, ids, lengths)
    before = perf_counter()
    again = forward(model, ids, lengths)
    duration = perf_counter()-before
    repeat = float(np.abs(warm-again).max())
    require(max(*errors, repeat) < 1e-5, "reference CLS mismatch")
    savez(root/"reference.npz", ix=ix, vectors=warm)
    meta = dict(signature=info["signature"], start=start, end=stamp(), query_max_abs=errors,
                repeat_max_abs=repeat, batch_s=duration, batch=BATCH, peak_mib=rss(),
                reference=sha(root/"reference.npz"), threads=torch.get_num_threads(),
                total_s=perf_counter()-t)
    seal(path, meta)
    print("BGE fixed inputs", meta, flush=True)


def content_hash(x, order):
    h = hashlib.sha256(order.tobytes())
    h.update(x.tobytes())
    return h.hexdigest()


def validate_shard(path, signature, ix):
    with np.load(path) as part:
        x = part["vectors"]
        require(str(part["signature"]) == signature and np.array_equal(part["ix"], ix)
                and str(part["checksum"]) == content_hash(x, ix)
                and x.shape == (len(ix), 1024) and x.dtype == np.float32 and np.isfinite(x).all()
                and np.max(abs(np.linalg.norm(x, axis=1)-1)) < 1e-5, "corrupt or stale shard")
        return x, json.loads(str(part["meta"]))


def worker(work, rank, workers):
    root = work/"bge"
    info, data = load_plan(work)
    require(sealed(root/"smoke.json")["signature"] == info["signature"], "smoke required")
    order, ids, lengths = data["order"], data["ids"], data["lengths"]
    begin, t = stamp(), perf_counter()
    model = None
    fresh, cached = 0, 0
    for part in range(rank, info["shards"], workers):
        ix = order[part*SHARD:(part+1)*SHARD]
        path = root/"shards"/f"{part:05d}.npz"
        if path.exists():
            validate_shard(path, info["signature"], ix)
            cached += len(ix)
            continue
        if model is None:
            model = load_model()
            forward(model, ids[ix[:BATCH]], lengths[ix[:BATCH]])
            print("ready", rank, stamp(), "warmup", BATCH, "cached", cached, flush=True)
        start, now = stamp(), perf_counter()
        results, times = [], []
        for i in range(0, len(ix), BATCH):
            chunk = ix[i:i+BATCH]
            t0 = perf_counter()
            results.append(forward(model, ids[chunk], lengths[chunk]))
            times.append(perf_counter()-t0)
        x = np.vstack(results)
        meta = dict(rank=rank, start=start, end=stamp(), seconds=perf_counter()-now,
                    peak_mib=rss(), times=times, threads=int(os.environ["OMP_NUM_THREADS"]),
                    affinity=sorted(os.sched_getaffinity(0)), docs=len(ix), tokens=int(lengths[ix].sum()))
        savez(path, ix=ix, vectors=x, signature=info["signature"],
              checksum=content_hash(x, ix), meta=json.dumps(meta))
        fresh += len(ix)
        print(stamp(), "worker", rank, "shard", part, "fresh", fresh, "cached", cached,
              "docs/s", round(len(ix)/meta["seconds"], 3), "maxlen", int(lengths[ix].max()), flush=True)
    print("finished", rank, begin, stamp(), "elapsed", perf_counter()-t, fresh, cached, flush=True)


def assemble(work, hashes):
    root = work/"bge"
    info, data = load_plan(work)
    require(np.array_equal(hashes, data["hashes"]), "text mapping")
    out = np.empty((len(hashes), 1024), dtype=np.float32)
    order, meta, paths = data["order"], [], []
    require(np.array_equal(np.sort(order), np.arange(len(order))), "shard coverage")
    for j in range(info["shards"]):
        path = root/"shards"/f"{j:05d}.npz"
        ix = order[j*SHARD:(j+1)*SHARD]
        vecs, s = validate_shard(path, info["signature"], ix)
        out[ix] = vecs
        meta.append(s)
        paths.append(path)
    require(sum(m["tokens"] for m in meta) == info["tokens"], "encoded tokens")
    verify(root/"reference.npz", sealed(root/"smoke.json")["reference"])
    with np.load(root/"reference.npz") as ref:
        err = float(abs(out[ref["ix"]]-ref["vectors"]).max())
        require(err < 1e-5, "batching consistency")
    times = [s for m in meta for s in m["times"]]
    stats = dict(signature=info["signature"], start=min(m["start"] for m in meta),
                 end=max(m["end"] for m in meta), peak_mib=max(m["peak_mib"] for m in meta),
                 threads=sorted({m["threads"] for m in meta}), workers=len({m["rank"] for m in meta}),
                 batches=timings(sum(times), times), max_abs=err, files=inventory(root, paths))
    seal(root/"complete.json", stats)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("stage", choices=("prepare", "smoke", "worker"))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    work = roots(args.run)[0]
    if args.stage == "worker":
        require(0 <= args.rank < args.workers, "rank")
        with (work/"bge"/f"worker-{args.rank}.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker(work, args.rank, args.workers)
    else:
        {"prepare": prepare, "smoke": smoke}[args.stage](work)
