import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tokenes_r.data import make_orders, question_key
from tokenes_r.ops.formal_perturbations import (
    OBSERVATIONS, READER, SEED, fields, g0_report, generate, generation_phase, order_bank,
)
from tokenes_r.storage import config_id, open_run


class FormalPerturbationTests(unittest.TestCase):
    def test_g2_extends_the_formal_g0_orders_and_enumerates_low_budgets(self):
        key = ("hotpotqa", "train", "sample")
        hits = [dict(rank=i + 1, title="title", id=str(i), score=0.0, text=f"body {i}") for i in range(8)]
        seed, official_g0 = make_orders(hits, key, SEED)
        g2_seed, g2_orders = order_bank(key, 8)
        self.assertEqual(seed, g2_seed)
        self.assertEqual(official_g0, [[hits[i] for i in order] for order in g2_orders[:4]])
        self.assertEqual(sum(OBSERVATIONS.values()), 44)
        for k, count in OBSERVATIONS.items():
            with self.subTest(k=k):
                seed, orders = order_bank(key, k)
                self.assertEqual((seed, orders), order_bank(key, k))
                self.assertEqual(orders[0], tuple(range(k)))
                self.assertEqual(len(set(orders)), count)
                self.assertTrue(all(set(order) == set(range(k)) for order in orders))
        self.assertEqual(order_bank(key, 2)[1], [(0, 1), (1, 0)])

    def test_g0_requires_all_200_questions_and_at_least_20_flips(self):
        config = {"generation": {"readers": {READER: {}}, "decode": {"max_tokens": 256}, "timeout_seconds": 90}}
        manifest = dict(config=config, config_id=config_id(config), run_id="test")
        g0 = {}
        for index in range(200):
            q = dict(dataset="hotpotqa", split="train", qid=str(index))
            for order in range(4):
                key = (*question_key(q), READER, 8, order)
                g0[key] = (q, [], dict(q, k=8, order_id=order))
        final_key = ("hotpotqa", "train", "19", READER, 8, 3)

        def row(key, correct):
            return dict(**fields(manifest), **g0[key][2], phase=generation_phase(key), workers=1,
                        reader=READER, status="ok", token_check="match", input_tokens=5,
                        engine_input_tokens=5, cached_input_tokens=0, output_tokens=2,
                        request_started_at=1.0, request_seconds=1.0, prompt_tokens=5,
                        acc=correct, em=correct, f1=float(correct))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "test"
            with open_run(output, manifest, False) as (journal, _):
                for key in g0:
                    if key != final_key:
                        journal.append("prediction", key, row(key, int(int(key[2]) < 19 and key[-1] == 3)))
                with patch("tokenes_r.ops.formal_perturbations.audit_prediction"):
                    self.assertEqual(g0_report(output, journal, manifest, g0, None), "INCOMPLETE")
                    journal.append("prediction", final_key, row(final_key, 1))
                    self.assertEqual(g0_report(output, journal, manifest, g0, None), "PASS")
                    journal.db.execute("DELETE FROM attempts WHERE key LIKE '%\"19\",\"14b\",8,3]'")
                    journal.append("prediction", final_key, row(final_key, 0))
                    self.assertEqual(g0_report(output, journal, manifest, g0, None), "FAIL")

    def test_serial_resume_reuses_terminal_keys_and_retries_transient_errors(self):
        q = dict(dataset="hotpotqa", split="train", qid="q")
        items = {(*question_key(q), READER, 8, i): (q, [], dict(q, k=8, order_id=i)) for i in (1, 2, 3)}
        calls = []

        def observe(item):
            order = item[2]["order_id"]
            calls.append(order)
            if order == 2 and calls.count(2) == 1:
                return dict(status="api_error", acc=None)
            return dict(status="ok", acc=1)

        config = {}
        manifest = dict(config=config, config_id=config_id(config), run_id="test")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "test"
            tracking = dict(**fields(manifest), phase="g0")
            with open_run(output, manifest, False) as (journal, _):
                self.assertFalse(generate(journal, items, observe, tracking))
            with open_run(output, manifest, True) as (journal, _):
                self.assertTrue(generate(journal, items, observe, tracking))
                self.assertTrue(generate(journal, items, observe, tracking))
        self.assertEqual(calls, [1, 2, 3, 2])
