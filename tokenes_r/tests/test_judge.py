import json
import sqlite3
import time
import unittest
from contextlib import closing
from unittest.mock import patch

from tokenes_r.ops.judge_inputs import MODEL, digest, messages
from tokenes_r.ops.judge_run import ROUNDS, batch, journal, parse, select


def response(text="TRUE", stop="stop"):
    return dict(model=MODEL, choices=[dict(text=text, finish_reason=stop)],
                usage=dict(prompt_tokens=2, completion_tokens=2))


class JudgeTest(unittest.TestCase):
    def test_exact_and_isolated(self):
        q = dict(question="Who? ", answers=["A", "B"], prediction="reason", k=8,
                 order_id=2, messages=["passage"], acc=1)
        msgs = messages(q, "b")
        self.assertEqual(json.loads(msgs[1]["content"]),
                         {"Question": "Who? ", "Reference answer(s)": ["A", "B"], "Predicted answer": "b"})
        self.assertEqual(msgs, messages(dict(q, k=0, acc=0), "b"))
        for other in (messages(q, "B"), messages(dict(q, answers=["B", "A"]), "b"),
                      messages(dict(q, question="Who?"), "b")):
            self.assertNotEqual(digest(msgs), digest(other))

    def test_strict(self):
        item = dict(input_tokens=2)
        for word, score in [("TRUE", 1), (" FALSE\n", 0)]:
            self.assertEqual(parse(response(word), item), ("ok", score))
        for word in ["true", "True", "", "TRUE.", "FALSE TRUE", "FALSE because"]:
            self.assertEqual(parse(response(word), item), ("invalid_output", None))
        self.assertEqual(parse(response(stop="length"), item), ("invalid_output", None))
        self.assertEqual(parse(response(), dict(input_tokens=1)), ("infrastructure", None))

    def test_concurrency(self):
        stats = [dict(workers=w, seconds=10/w, different=[]) for w in ROUNDS]
        self.assertEqual(select(stats), 32)
        for trial in stats[5:]:
            trial["different"] = ["a"]
        self.assertEqual(select(stats), 2)
        stats[2]["seconds"] = 11
        self.assertEqual(select(stats), 1)
        stats[1]["different"] = ["b"]
        with self.assertRaises(ValueError):
            select(stats)

    @patch("tokenes_r.ops.judge_run.responses")
    def test_journal(self, api):
        failure = dict(judge_id="key", status="invalid_output", semantic_acc=None)
        success = dict(judge_id="key", status="ok", semantic_acc=0)
        api.side_effect = [[failure], [success], [success]]
        item = dict(judge_id="key", input_tokens=2, prompt=[1, 2])
        cfg = dict(judge=dict(url="mock"), timeout_seconds=1)
        with closing(sqlite3.connect(":memory:")) as db:
            journal(db, "abc")
            args = db, "main", cfg, [item], 1, time.time()+60
            with self.assertRaises(SystemExit):
                batch(*args)
            self.assertEqual(batch(*args)[0], {"key": 0})
            self.assertEqual(api.call_args.args[1][0]["prompt"], [1, 2])
            journal(db, "abc")
            with self.assertRaises(sqlite3.IntegrityError):
                batch(*args)
            with self.assertRaises(ValueError):
                journal(db, "other")
            self.assertEqual(db.execute("SELECT status FROM attempts ORDER BY rowid").fetchall(),
                             [("invalid_output",), ("ok",)])


class JudgeAnalysisTest(unittest.TestCase):
    def test_clusters(self):
        from tokenes_r.ops.judge_analysis import summarize
        import numpy as np
        rows = [dict(qid=i, string_acc=i, semantic_acc=a, status="ok", em=i, f1=i, reader_tokens=5)
                for i, a in [(0, 0), (0, 1), (1, 1), (1, 0)]]
        stats = summarize(rows, 2, np.array([[0, 0], [1, 1]]))
        self.assertEqual(stats["delta"], 0)
        self.assertAlmostEqual(stats["ci_low"], -.475)
        self.assertAlmostEqual(stats["ci_high"], .475)
        self.assertEqual(stats["string_acc_flips"], 0)
        self.assertEqual(stats["semantic_acc_flips"], 2)
        self.assertEqual(stats["given0"], .5)
        self.assertEqual(stats["share10"], .25)

    def test_distinct_and_sparse(self):
        from tokenes_r.ops.judge_analysis import sample, GRID, cell
        from collections import Counter
        rows = [dict(qid=i, k=k, status="ok", string_acc=i % 2, semantic_acc=i % 2 if i >= 6 else 1-i % 2)
                for k in GRID for i in range(200)]
        picked = sample(rows)
        self.assertEqual(sample(rows), picked)
        self.assertEqual(len({r["qid"] for r in picked}), 100)
        self.assertEqual(set(Counter(r["k"] for r in picked).values()), {12, 13})
        self.assertEqual(Counter(map(cell, picked))["01"], 3)
        self.assertEqual(Counter(map(cell, picked))["10"], 3)

    @patch("tokenes_r.ops.judge_worker.submit")
    def test_stream(self, submit):
        from tokenes_r.ops.judge_worker import stream
        submit.side_effect = lambda i, *args: i
        self.assertEqual(sorted(stream([[i] for i in range(11)], {}, 4, time.time()+60, 1, "mock")), list(range(11)))
        self.assertEqual(list(stream([[1]], {}, 1, time.time(), 1, "mock")), [])

    def test_worker_payload(self):
        from tokenes_r.ops.judge_worker import stream
        from tokenes_r.ops.judge_inputs import DECODE
        with patch("tokenes_r.ops.judge_worker.HTTPConnection") as create:
            conn = create.return_value
            http = conn.getresponse.return_value
            http.status = 200
            http.read.return_value = json.dumps(response()).encode()
            records = list(stream([[1, 2], [2, 3]], dict(model=MODEL, **DECODE),
                                  1, time.time()+60, 1, "http://localhost:12345/v1"))
            self.assertEqual([r["index"] for r in records], [0, 1])
            self.assertEqual(create.call_count, 1)
            self.assertEqual(conn.request.call_args.args[:2], ("POST", "/v1/completions"))
            self.assertEqual(json.loads(conn.request.call_args.args[2]),
                             dict(model=MODEL, prompt=[2, 3], **DECODE))
            self.assertEqual(parse(records[0]["response"], dict(input_tokens=2)), ("ok", 1))

    def test_blind_forms(self):
        import tempfile
        from pathlib import Path
        from tokenes_r.ops.judge_analysis import blind, GRID, DATASETS
        from tokenes_r.ops.judge_inputs import lines
        groups = {d: [dict(dataset=d, qid=i, judge_id=i, k=k, status="ok", string_acc=i%2, semantic_acc=i//2%2)
                      for k in GRID for i in range(200)] for d in DATASETS}
        req = {i: dict(messages=messages(dict(question=str(i), answers=["A"]), "B")) for i in range(200)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = blind(root, groups, req)
            self.assertEqual(len({(r["dataset"], r["qid"]) for r in sample}), 500)
            for name in ("reviewer_a", "reviewer_b", "adjudication"):
                form = list(lines(root / (name+".jsonl")))
                self.assertEqual([r["blind_id"] for r in form], [r["blind_id"] for r in sample])
                for row in form:
                    self.assertIsNone(row["human_score"])
                    self.assertEqual(set(row), {"blind_id", "Question", "Reference answer(s)", "Predicted answer",
                                                 "human_score", "notes"})
            self.assertEqual(blind(root, groups, req), sample)
            (root / "reviewer_a.jsonl").write_text("changed")
            with self.assertRaises(ValueError):
                blind(root, groups, req)
            self.assertEqual((root / "reviewer_a.jsonl").read_text(), "changed")
