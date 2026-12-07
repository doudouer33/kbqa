"""Raw HotpotQA train sampling and fixed-content G0 order perturbations."""

import hashlib
import json
import math
import os
import random

K = 8
ORDER_COUNT = 4
QUESTION_FIELDS = ("dataset", "split", "qid")


def question_key(row):
    return tuple(row[field] for field in QUESTION_FIELDS)


def sample_train(path, count, seed=42):
    import ijson

    if path.name != "hotpot_train_v1.1.json":
        raise ValueError("G0 expects the original hotpot_train_v1.1.json")
    if count < 1:
        raise ValueError("sample size must be positive")

    questions = {}
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        if source.read(1) != b"[":
            source.seek(0)
            if not source.read(4096).lstrip().startswith(b"["):
                raise ValueError("HotpotQA train must contain a JSON array")
        source.seek(0)
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        for row in ijson.items(source, "item"):
            qid, question, answer = (row[field] for field in ("_id", "question", "answer"))
            if not all(isinstance(value, str) and value.strip() for value in (qid, question, answer)):
                raise ValueError("HotpotQA train has an empty or invalid ID, question, or answer")
            if qid in questions:
                raise ValueError(f"duplicate HotpotQA qid {qid!r}")
            titles = list(dict.fromkeys(fact[0] for fact in row.get("supporting_facts", [])))
            questions[qid] = dict(dataset="hotpotqa", split="train", qid=qid, question=question,
                                  answers=[answer], gold_titles=titles or None)
        after = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("HotpotQA train changed during sampling")

    if count > len(questions):
        raise ValueError(f"requested {count} questions from a source with {len(questions)}")
    qids = random.Random(seed).sample(sorted(questions), count)
    identity = dict(path=str(path.resolve()), version="hotpot_train_v1.1", dataset="hotpotqa",
                    split="train", sha256=digest, source_count=len(questions),
                    sample_seed=seed, sample_algorithm="sorted_qid_then_python_random_sample", qids=qids)
    return identity, [questions[qid] for qid in qids]


def validate_hits(hits, limit):
    if len(hits) != limit:
        raise ValueError(f"expected {limit} ranked hits, received {len(hits)}")
    for rank, hit in enumerate(hits, 1):
        if hit["rank"] != rank:
            raise ValueError("hits must preserve contiguous original ranks")
        if not all(isinstance(hit[field], str) and hit[field].strip() for field in ("id", "title", "text")):
            raise ValueError(f"empty or invalid hit field at rank {rank}")
        if type(hit["score"]) not in (float, int) or not math.isfinite(hit["score"]):
            raise ValueError(f"invalid BM25 score at rank {rank}")
    if len({hit["id"] for hit in hits}) != limit or len({hit["text"].strip() for hit in hits}) != limit:
        raise ValueError("duplicate paragraph IDs or text in BM25 hits")


def make_orders(hits, key, seed):
    """Use top-8 from the saved list and record a stable per-question RNG seed."""
    prefix = hits[:K]
    validate_hits(prefix, K)
    seed_bytes = json.dumps([seed, *key, K], ensure_ascii=False, separators=(",", ":")).encode()
    question_seed = hashlib.sha256(seed_bytes).hexdigest()
    rng = random.Random(int(question_seed, 16))
    original = tuple(range(K))
    orders = [original]
    while len(orders) < ORDER_COUNT:
        candidate = tuple(rng.sample(original, K))
        if candidate not in orders:
            orders.append(candidate)
    return question_seed, [[prefix[index] for index in order] for order in orders]
