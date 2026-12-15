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

    @patch("tokenes_r.ops.judge_run.request_json")
    def test_journal(self, api):
        api.side_effect = [response("???"), response("FALSE"), response("FALSE")]
        item = dict(judge_id="key", input_tokens=2, prompt=[1, 2])
        cfg = dict(judge=dict(url="mock"), timeout_seconds=1)
        with closing(sqlite3.connect(":memory:")) as db:
            journal(db, "abc")
            args = db, "main", cfg, [item], 1, time.time()+60
            with self.assertRaises(SystemExit):
                batch(*args)
            self.assertEqual(batch(*args)[0], {"key": 0})
            self.assertEqual(api.call_args.args[1]["prompt"], [1, 2])
            journal(db, "abc")
            with self.assertRaises(sqlite3.IntegrityError):
                batch(*args)
            with self.assertRaises(ValueError):
                journal(db, "other")
            self.assertEqual(db.execute("SELECT status FROM attempts ORDER BY rowid").fetchall(),
                             [("invalid_output",), ("ok",)])
