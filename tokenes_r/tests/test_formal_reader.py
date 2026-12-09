import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tokenes_r.g1_retrieval import KS
from tokenes_r.ops.formal_reader import generate
from tokenes_r.ops.formal_report import calibration_sample, differences, resamples, save_calibration
from tokenes_r.storage import config_id, open_run


class FakeReader:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def observe(self, question, paragraphs):
        self.calls += 1
        status = next(self.responses)
        return dict(status=status, acc=1 if status == "ok" else None,
                    token_check="match", output_tokens=1)


class FormalReaderTests(unittest.TestCase):
    def test_resume_distinguishes_budgets_and_reuses_scored_keys(self):
        question = dict(dataset="frames", split="dev", qid="100")
        contexts = [(question, [], dict(**question, k=k, order_id=0)) for k in (0, 1, 2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            config = {"experiment": "g1"}
            manifest = dict(config=config, config_id=config_id(config))
            with open_run(path, manifest, False) as (journal, _):
                client = FakeReader(["ok", "api_error", "ok"])
                self.assertFalse(generate(journal, contexts, "14b", client, {}, None))
                self.assertEqual(client.calls, 3)
            with open_run(path, manifest, True) as (journal, _):
                client = FakeReader(["ok"])
                self.assertTrue(generate(journal, contexts, "14b", client, {}, None))
                self.assertEqual(client.calls, 1)
                self.assertEqual({k[-2]: r["attempt"] for k, r in journal.latest("prediction").items()},
                                 {0: 1, 1: 2, 2: 1})
                self.assertTrue(generate(journal, contexts, "14b", client, {}, None))
                self.assertEqual(client.calls, 1)

    def test_blind_calibration_is_fixed_and_preserves_existing_labels(self):
        questions = [dict(dataset="frames", split="dev", qid=str(i), question=f"Test {i}?",
                          answers=["Gold"], reasoning_types=[str(i % 4)]) for i in range(200)]
        predictions = {("frames", "dev", str(i), "14b", k, 0): dict(
            k=k, acc=i % 2, status="ok", extracted_answer="Answer")
            for i in range(200) for k in KS}
        selected = calibration_sample(questions, predictions)
        self.assertEqual(selected, calibration_sample(questions, predictions))
        self.assertEqual(len({q["qid"] for q, row in selected}), 100)
        self.assertEqual(set(Counter(row["k"] for _, row in selected).values()), {12, 13})
        self.assertEqual(Counter(row["acc"] for _, row in selected), {0: 50, 1: 50})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            save_calibration(path, {}, questions, predictions)
            destination = path / "calibration"
            self.assertNotIn('"auto_acc"', (destination / "blinded.jsonl").read_text())
            sheet = destination / "annotator-1.jsonl"
            original = sheet.read_text()
            self.assertIn('"correct":null', original)
            update = original.replace('"correct":null', '"correct":1', 1)
            sheet.write_text(update)
            save_calibration(path, {}, questions, predictions)
            self.assertEqual(sheet.read_text(), update)

    def test_paired_interval_resamples_within_question(self):
        paired = differences([1, 1, 0, 0], [1, 1, 0, 0], resamples(4, 1000))
        self.assertEqual(paired, dict(delta=0.0, ci95=[0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
