"""P0 read-only reconstruction. Never use observations as model features."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import ujson

from ...adapters import prompt_messages
from ...evaluate import normalize_answer
from ...g1_coverage import title_key
from ...g1_recall import per_question, summarize as g1_summary
from ...g1_retrieval import validate_hits
from ...ops.formal_perturbations import order_bank
from ...routing.ordinal import folds
from ..learning_curve.common import norm
from .common import (BATCHES, DATASETS, G1, G2, GOLD, K, LC, OLD, MAPPING, READER, SIZES,
                     STRING, check_files, implementation, inventory, key, read, require, roots,
                     rows, same_keys, savez, seal, sealed, sha, stamp, table, unique, verify)
from .labels import summarize, validate_order

STATUS = ("ok", "format_error", "truncated")


def question_pool():
    qs, duplicate = [], defaultdict(list)
    for b, (source, sample) in enumerate(((OLD, G1), (LC, LC))):
        items = list(rows(source/"questions.jsonl"))
        manifest = read(sample/"samples.json")
        require(manifest["seed"] == 42 and len(items) == 1000, "sampling")
        require(Counter(q["dataset"] for q in items) ==
                dict.fromkeys(DATASETS[:4 if b else 5], 250 if b else 200), "dataset sizes")
        for d, s in manifest["sources"].items():
            require(s["qids"] == [q["qid"] for q in items if q["dataset"] == d], f"sample {d}")
        for q in items:
            require(q["split"] == ("dev" if q["dataset"] == "frames" else "train"), "split")
            require(norm(q) and q["question"].strip(), "empty question")
            duplicate[norm(q)].append(len(qs))
            qs.append(q)
    keys = list(unique(qs))
    with np.load(STRING) as orig, np.load(LC/"observed.npz") as obs, np.load(LC/"labels.npz") as labels:
        require(np.array_equal(orig["keys"], keys[:1000]) and np.array_equal(obs["keys"], keys[1000:])
                and np.array_equal(labels["keys"], keys[1000:]), "historical row order")
        ds = np.asarray(keys)[:1000, 0]
        require(np.array_equal(ds, orig["dataset"]), "dataset order")
        fold = orig["fold"]
        require(np.array_equal(fold, folds(ds)), "split mismatch")
        for f in range(5):
            require(Counter(ds[fold == f]) == dict.fromkeys(DATASETS, 40), "fold sizes")
    groups = [v for v in duplicate.values() if len(v) > 1]
    require(not any(max(v) >= 1000 for v in groups), "expanded pool text overlap")
    cross = [v for v in groups if len(set(fold[v])) > 1]
    return qs, np.r_[fold, np.full(1000, -1)], dict(original_text_duplicate_groups=len(groups),
            original_cross_fold_duplicate_groups=len(cross), added_overlap=0, duplicate_keys=0)


def retrieval_records(questions, batch):
    root = LC if batch else G1
    m = read(root/"bm25/manifest.json")
    docs = unique(rows(root/"bm25/retrieval.jsonl"))
    same_keys(map(key, questions), docs, "retrieval")
    for r in docs.values():
        require(r["status"] == "ok" and r["config_id"] == m["config_id"], "retrieval status")
        validate_hits(r["hits"])
        require(all(h["id"].startswith("20230601.en:") for h in r["hits"]), "snapshot")
    return docs


def evidence(q, retrieved, articles, reference, batch):
    """Rebuild the G1 prefixes. Preserve NA separately for unmapped evidence."""
    record = per_question(dict(q, gold_titles=None) if batch else q, retrieved, articles)
    if not batch:
        require(record == reference[key(q)], f"G1 evidence: {key(q)}")
        require((q["dataset"] in GOLD) == (record["evidence_type"] == "gold_articles"), "gold type")
    aliases = {normalize_answer(s) for s in q["answers"]} - {""}
    whole = np.full(64, -1, dtype=int)
    substring = whole.copy()
    gold = whole.copy()
    items = record["evidence"]
    available = [e["snapshot"] for e in items if e.get("snapshot")]
    ids = {(title_key(a["title"]), a["article_id"]): i for i, a in enumerate(available, 1)}
    for i, h in enumerate(retrieved["hits"]):
        if items:
            gold[i] = ids.get((title_key(h["title"]), h["article_id"]), 0)
        if aliases:
            text = normalize_answer(h["text"])
            whole[i] = any(f" {s} " in f" {text} " for s in aliases)
            substring[i] = any(s in text for s in aliases)
    matched = []
    for k in K:
        prefix = record["prefix"][str(k)]
        if aliases:
            require(prefix["answer_hit"] == bool(substring[:k].any())
                    and prefix["whole_token_answer_hit"] == bool(whole[:k].any()), "alias prefix")
        else:
            require(prefix["answer_hit"] is None and prefix["whole_token_answer_hit"] is None, "NA")
        if items:
            require(prefix["total_evidence"] == len(items) and
                    prefix["matched_evidence"] == len(set(gold[:k]) - {0}), "article ranks")
            matched.append(prefix["matched_evidence"])
        else:
            matched.append(-1)
    return dict(gold=gold, whole=whole, substring=substring, matched=matched,
                total=len(items) or -1, available=len(available) if items else -1,
                absent=sum(e["status"] == "title_absent" for e in items) if items else -1,
                unaligned=sum(e["status"] not in ("direct", "title_absent") for e in items) if items else -1), record


def obs_key(r):
    return (*key(r), r["reader"], r["k"], r["order_id"])


def verify_terminal(r, manifest, q, hits, order, seed):
    validate_order(hits, r)
    require(r["original_ranks"] == [i+1 for i in order] and r["order_seed"] == seed, "order bank")
    require(r["config_id"] == manifest["config_id"] and r["reader_config_id"] == READER
            and r["prompt"] == "v6" and r["reader"] == "14b" and r["workers"] == 1
            and r["response_model"] == "Qwen2.5-14B-Instruct", "Reader identity")
    messages = prompt_messages(q["question"], [hits[i] for i in order])
    messages[0]["content"] = manifest["config"]["prompt"]["system"]
    require(r["messages"] == messages, "Reader text differs from cached prefix")
    inp, out = r["input_tokens"], r["output_tokens"]
    usage = r["usage"]
    require(r["token_check"] == "match" and inp == r["engine_input_tokens"] == r["prompt_tokens"]
            == len(r["prompt_token_ids"]) == usage["prompt_tokens"] and inp > 0
            and out == usage["completion_tokens"] and 0 < out <= 256
            and usage["total_tokens"] == inp+out and usage == r["raw_response"]["usage"], "usage")
    require(r["status"] in STATUS and r["acc"] in (0, 1)
            and (r["status"] == "ok" or r["acc"] == 0)
            and r["finish_reason"] == ("length" if r["status"] == "truncated" else "stop"), "status")


def retries(root, expected, batch):
    db_path = root/"run.sqlite3"
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)) as db:
        require(json.loads(db.execute("SELECT manifest FROM run").fetchone()[0]) ==
                read(root/"manifest.json"), "journal identity")
        counts = dict(db.execute("SELECT key, count(*) FROM attempts WHERE kind='prediction' GROUP BY key"))
        same_keys(expected, [tuple(json.loads(k)) for k in counts], "journal")
        failed = []
        for encoded, n in counts.items():
            if n > 1:
                seq = [json.loads(row[0]) for row in db.execute(
                    "SELECT record FROM attempts WHERE kind='prediction' AND key=? ORDER BY attempt",
                    (encoded,))]
                require(seq[-1]["status"] in STATUS and all(r["status"] == "api_error" for r in seq[:-1])
                        and all(obs_key(r) == tuple(json.loads(encoded)) for r in seq), "attempts")
                failed.extend([tuple(json.loads(encoded))] * (n-1))
    require(len(failed) == (6 if batch else 0), "retry count")
    return failed


def audit_batch(all_q, selected, batch, smoke):
    root = LC/"reader" if batch else OLD
    qmap = unique(selected)
    idx = {k: i for i, k in enumerate(qmap)}
    docs = retrieval_records(all_q, batch)
    old_coverage = unique(rows(G1/"per_question_coverage.jsonl")) if not batch else {}
    articles = unique(rows(G1/"article_coverage.jsonl"),
                      lambda a: (a["dataset"], a["host"], a["title_key"])) if not batch else {}
    if not batch:
        same_keys(docs, old_coverage, "G1 coverage")
    expected = {}
    ev, records = [], []
    for ident, q in qmap.items():
        data, record = evidence(q, docs[ident], articles, old_coverage, batch)
        ev.append(data)
        records.append(record)
        for k, count in zip(K, SIZES[batch]):
            seed, orders = order_bank(ident, k)
            for o, order in enumerate(orders[:count]):
                expected[(*ident, "14b", k, o)] = (order, seed if o else None)
    if not batch and not smoke:
        computed = g1_summary(records, articles)
        require(computed == read(G1/"summary.json")["datasets"], "all G1 curves")
        require([computed[d]["curve"]["64"]["all_evidence_questions"] for d in GOLD]
                == [79, 19, 26], "gold recall")
    mapping = {} if batch else unique((r for r in rows(MAPPING) if key(r) in idx), obs_key)
    if not batch:
        same_keys(expected, mapping, "mapping")
    m = read(root/"manifest.json")
    y = np.full((len(idx), 8, 8), -1, dtype=np.int8)
    ranks = np.zeros(y.shape + (64,), np.int8)
    inp, out = (np.zeros(y.shape, dtype=np.int32) for _ in range(2))
    status = np.full_like(y, -1)
    seen, order_sets = set(), defaultdict(set)
    phase_tokens = Counter()
    with (root/"predictions.jsonl").open("rb") as f:
        for line in f:
            r = ujson.loads(line)
            if smoke and key(r) not in idx:
                continue
            ident = obs_key(r)
            require(ident not in seen, f"duplicate observation: {ident}")
            seen.add(ident)
            if ident not in expected:
                continue
            qk, k, o = ident[:3], r["k"], r["order_id"]
            verify_terminal(r, m, qmap[qk], docs[qk]["hits"], *expected[ident])
            bank = order_sets[qk, k]
            order = tuple(r["original_ranks"])
            require(order not in bank, "duplicate permutation")
            bank.add(order)
            pos = idx[qk], K.index(k), o
            y[pos] = r["acc"]
            ranks[pos][:k] = order
            inp[pos], out[pos] = r["input_tokens"], r["output_tokens"]
            status[pos] = STATUS.index(r["status"])
            if not batch:
                other = mapping[ident]
                require(other["string_acc"] == r["acc"] and other["reader_tokens"] == inp[pos]
                        and other["status"] == r["status"], "mapping mismatch")
                phase_tokens[r["phase"], k] += int(inp[pos])
    same_keys(expected, seen, "terminal observations")
    failures = [] if smoke else retries(root, expected, batch)
    if not smoke:
        profile = read(root/"input_profile.json")
        summary = read(root/"summary.json")
        if batch:
            require(summary["input"] == inp.sum() and summary["output"] == out.sum()
                    and summary["api_error"] == len(failures), "added tokens")
            require(all(profile[str(k)]["total"] == inp[:, j].sum() for j, k in enumerate(K)), "profile")
        else:
            require(phase_tokens == {(r["phase"], r["k"]): r["tokens"] for r in profile["cells"]},
                    "phase totals")
            require(summary["scored"] == len(seen) == 44000, "original scored")
        require(((status == 1).sum(), (status == 2).sum()) == ((0, 9) if batch else (13, 33)),
                "format/truncation counts")
    pick = np.array([i for i, q in enumerate(all_q) if key(q) in idx])
    with np.load(LC/"labels.npz" if batch else STRING) as ref:
        require(np.array_equal(ref["keys"][pick], list(idx)), "label order")
        require(np.array_equal(y[:, :, 0].argmax(1), ref["singleA"][pick]), "singleA")
        if batch:
            with np.load(LC/"observed.npz") as added:
                mask = y[:, :, :4] >= 0
                require(np.array_equal(added["observed"][pick][mask], y[:, :, :4][mask]), "added slots")
        else:
            require(np.array_equal(y[:, :, 0], ref["acc"][pick])
                    and np.array_equal(inp[:, :, 0], ref["tokens"][pick]), "original lookup")
    print(BATCHES[batch], "questions", len(idx), "observations", len(seen), "recovered", len(failures),
          flush=True)
    audit = []
    ds = np.asarray(list(idx))[:, 0]
    for d in list(dict.fromkeys(ds)) + ["all"]:
        chosen = np.ones(len(ds), bool) if d == "all" else ds == d
        for j, k in enumerate(K):
            n = int(chosen.sum())
            s = status[chosen, j]
            got = int((s >= 0).sum())
            expected_n = n*SIZES[batch][j]
            audit.append(dict(batch=BATCHES[batch], dataset=d, k=k, questions=n, expected=expected_n,
                              observed=got, missing=expected_n-got, extra=0, duplicates=0,
                              complete=got/expected_n, original=n, ok=int((s == 0).sum()),
                              format_error=int((s == 1).sum()), truncated=int((s == 2).sum()),
                              recovered_api_errors=sum(x[-2] == k and (d == "all" or x[0] == d)
                                                       for x in failures),
                              input_tokens=int(inp[chosen, j].sum()), output_tokens=int(out[chosen, j].sum())))
    return dict(y=y, ranks=ranks, inp=inp, out=out, status=status,
                **{name: np.asarray([r[name] for r in ev]) for name in ev[0]}), audit


def reconcile(labels, arr):
    for b, (n, z, a) in enumerate(((671, 210, 259), (614, 216, 255))):
        subset = [r for r in labels if r["batch"] == BATCHES[b] and not r["closed"]]
        require((len(subset), sum(r["z"] for r in subset), sum(r["z_a"] for r in subset)) == (n, z, a),
                "rescue totals")
        require(all(r["z_a"] >= r["z"] for r in subset), "A must contain original")
        if not b:
            require(Counter((r["z_b"], r["z"]) for r in subset) ==
                    {(0, 0): 408, (0, 1): 6, (1, 0): 53, (1, 1): 204}, "B transition")
            for d, (pos, neg) in zip(DATASETS, [(52, 75), (40, 35), (59, 67), (22, 148), (37, 136)]):
                require(Counter(r["z"] for r in subset if r["dataset"] == d) ==
                        {1: pos, 0: neg}, "dataset labels")
    y = arr["y"][:1000, :, 0]
    require(((y[:, 0] == 0) & (y[:, 4] == 1)).sum() == 125
            and ((y[:, 0] == 1) & (y[:, 4] == 0)).sum() == 85, "k=8 transitions")
    require((arr["y"] >= 0).sum() == 68000 and (arr["y"][:, :, 0] >= 0).sum() == 16000, "slots")


def main(work, smoke):
    start = stamp()
    dest = work/("smoke_audit" if smoke else "audit")
    pf = sealed(work/"preflight.json")
    code = implementation("audit.py", "labels.py")
    lock = dest/"complete.json"
    if lock.exists():
        previous = sealed(lock)
        require(previous["implementation"] == code and previous["preflight"] == sha(work/"preflight.json"),
                "audit changed")
        check_files(dest, previous["artifacts"])
        return
    if not smoke:
        require(sealed(work/"smoke_audit/complete.json")["implementation"] == code, "smoke audit")
    for file in pf["files"]:
        verify(Path(file["path"]), file["sha256"])
    qs, fold, duplicates = question_pool()
    arrays, audit, indices = [], [], []
    for b in (0, 1):
        pool = qs[b*1000:(b+1)*1000]
        count = Counter()
        pick = []
        for i, q in enumerate(pool):
            if not smoke or count[q["dataset"]] < 2:
                count[q["dataset"]] += 1
                pick.append(q)
                indices.append(i+1000*b)
        block, checks = audit_batch(pool, pick, b, smoke)
        arrays.append(block)
        audit.extend(checks)
    arr = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    keys = [key(qs[i]) for i in indices]
    batch = np.array(indices)//1000
    labels = [dict(dataset=d, split=s, qid=q, batch=BATCHES[b], fold=int(f), **summarize(y, b))
              for (d, s, q), b, f, y in zip(keys, batch, fold[indices], arr["y"])]
    if not smoke:
        reconcile(labels, arr)
    table(dest/"labels.csv", labels)
    table(dest/"audit.csv", audit)
    savez(dest/"slots.npz", keys=np.array(keys), batch=batch, fold=fold[indices], **arr)
    artifacts = inventory(dest, [dest/n for n in ("slots.npz", "labels.csv", "audit.csv")])
    seal(lock, dict(preflight=sha(work/"preflight.json"), start=start, end=stamp(), implementation=code,
                    artifacts=artifacts, duplicates=duplicates, questions=len(labels),
                    valid=int((arr["y"] >= 0).sum())))
    print("PASS", dest, duplicates)


if __name__ == "__main__":
    main(roots(sys.argv[1])[0], "--smoke" in sys.argv)
