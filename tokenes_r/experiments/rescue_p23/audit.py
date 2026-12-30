"""Independent source replay without P1 parsing or training code, read-only V6 exports."""
from collections import Counter
import sys

import numpy as np
import ujson

from ..task2_rescue.common import (G1, K, LC, OLD, READER, STRING, require, savez,
                                   table)
from .common import N, Stage, paths, read_npz, validated


def records(path):
    with path.open("rb") as f:
        for line in f:
            row = ujson.loads(line)
            yield (row["dataset"], row["split"], row["qid"]), row


def audit(root):
    stage = Stage(root, "source_check", ["audit"], dict(inputs=validated(root, "input")))
    if stage.cached:
        return
    a = read_npz(root/"input/train.npz", ["keys", "fold", "closed", "ya", "z"])
    l = read_npz(root/"input/lookup.npz")
    b = read_npz(root/"input/diagnostic.npz", ["yb"])["yb"]
    cost = read_npz(root/"input/cost.npz")["inp"]
    original = np.load(STRING)
    added = np.load(LC/"labels.npz")
    keylist = [*map(tuple, original["keys"]), *map(tuple, added["keys"])]
    index = {q: i for i, q in enumerate(keylist)}
    require(len(index) == 2000 and np.array_equal(keylist, a["keys"])
            and np.array_equal(keylist[:N], l["keys"]), "source join")
    require(np.array_equal(original["fold"], a["fold"][:N])
            and np.array_equal(original["fold"], l["fold"])
            and np.all(a["fold"][N:] == -1), "outer assignments")
    slots = np.full((2000, 8, 8), -1, int)
    orig_em, orig_f1 = np.zeros((2, N, 8))
    elapsed = []
    stats = []
    for j, (pool, bm25, reader, count) in enumerate(((OLD, G1, OLD, 8), (LC, LC, LC/"reader", 4))):
        qs = [q for q, _ in records(pool/"questions.jsonl")]
        require(qs == keylist[j*N:(j+1)*N], "question order or pool")
        passages = {}
        for q, row in records(bm25/"bm25/retrieval.jsonl"):
            hits = row["hits"]
            require(row["status"] == "ok" and len(hits) == 64 and q not in passages,
                    "retrieval completeness")
            passages[q] = [h["id"] for h in hits]
            require(len(set(passages[q])) == 64 and [h["rank"] for h in hits] == list(range(1, 65))
                    and np.all(np.diff([h["score"] for h in hits]) <= 0), "original ranking")
            if "retrieval_seconds" in row:
                elapsed.append(row["retrieval_seconds"])
        require(set(passages) == set(qs), "retrieval keys")
        statuses = Counter()
        all_orders = set()
        for q, row in records(reader/"predictions.jsonl"):
            require(q in passages and row["reader"] == "14b" and row["reader_config_id"] == READER,
                    "reader identity")
            i = index[q]
            k, m = row["k"], row["order_id"]
            col = K.index(k)
            ranks = tuple(row["original_ranks"])
            require(0 <= m < (max(1, k) if k < 4 else count) and slots[i, col, m] == -1
                    and (q, k, ranks) not in all_orders, "invalid or duplicate order")
            all_orders.add((q, k, ranks))
            require(sorted(ranks) == list(range(1, k+1)) and (m or ranks == tuple(sorted(ranks)))
                    and row["paragraph_ids"] == [passages[q][h-1] for h in ranks], "wrong prefix")
            inp, out, usage = row["input_tokens"], row["output_tokens"], row["usage"]
            require(inp == len(row["prompt_token_ids"]) == usage["prompt_tokens"] and
                    out == usage["completion_tokens"] and usage["total_tokens"] == inp+out, "usage")
            score = row["acc"]
            status = ("ok", "format_error", "truncated").index(row["status"])
            statuses[status] += 1
            require(score in (0, 1) and (status == 0 or score == 0), "bad score")
            slots[i, col, m] = score
            if m == 0:
                require(inp == cost[i, col], "pre-generation cost")
                if i < N:
                    require((score, inp, out, status) == tuple(l[s][i, col] for s in
                            ("acc", "inp", "out", "status")), "deployment lookup")
                    orig_em[i, col], orig_f1[i, col] = row["em"], row["f1"]
        require(len(all_orders) == (44000, 24000)[j] and
                (statuses[1], statuses[2]) == ((13, 33), (0, 9))[j], "source terminal count")
        stats.append(dict(pool=("original", "added")[j], questions=len(qs), terminal=len(all_orders),
                          original=N*8, ok=statuses[0], format_error=statuses[1], truncated=statuses[2]))
        print(stats[-1], flush=True)
    closed = slots[:, 0, 0]
    z = np.array([int(any(r[1:, 0] == 1)) if not c else -1 for c, r in zip(closed, slots)])
    require(np.array_equal(z, a["z"]) and np.array_equal(closed, a["closed"]) and
            np.array_equal(slots[:, 1:, :4], a["ya"]) and np.array_equal(slots[:N, 3:, 4:], b)
            and np.array_equal(z == 1, np.r_[original["singleA"], added["singleA"]] > 0),
            "eligibility, A/B or Z")
    require(np.array_equal(np.bincount(z[:N]+1), [329, 461, 210]) and
            np.array_equal(np.bincount(z[N:]+1), [386, 398, 216]), "sample counts")
    require(len(elapsed) == N and np.isfinite(elapsed).all() and min(elapsed) >= 0,
            "original retrieval measurements")
    path = root/"source_check"
    table(path/"source.csv", stats)
    savez(path/"extra.npz", em=orig_em, f1=orig_f1, retrieval_s=np.array(elapsed))
    stage.finish([path/"extra.npz", path/"source.csv"], checks=68000,
                 historical_retrieval_seconds=sum(elapsed))


if __name__ == "__main__":
    audit(paths(sys.argv[1])[0])
