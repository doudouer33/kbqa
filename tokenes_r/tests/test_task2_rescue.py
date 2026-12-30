"""Small offline examples for the Conditional Rescue pilot."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tokenes_r.experiments.task2_rescue import common, config, labels


def bank(batch=0):
    y = np.full((8, 8), -1)
    for j, n in enumerate(common.SIZES[batch]):
        y[j, :n] = 0
    return y


class Contract(unittest.TestCase):
    def test_conditional_labels(self):
        y = bank()
        self.assertEqual(labels.summarize(y, 0)["z_a"], 0)
        y[3, 2] = 1
        self.assertEqual([labels.summarize(y, 0)[x] for x in ("z", "z_a", "z_b")], [0, 1, 0])
        y = bank()
        y[[3, 5], 0] = 1
        result = labels.summarize(y, 0)
        self.assertEqual((result["z"], result["z_b"], result["first"], result["mask"]),
                         (1, 0, 4, "0010100"))
        y[0, 0] = 1
        self.assertTrue(all(labels.summarize(y, 0)[x] is None for x in ("z", "z_a", "z_b")))
        y = bank(1)
        self.assertIsNone(labels.summarize(y, 1)["z_b"])
        self.assertEqual(labels.summarize(y, 1)["valid"], 24)
        y[1, 1] = 0
        with self.assertRaises(ValueError):
            labels.summarize(y, 1)

    def test_low_shared(self):
        y = bank()
        y[2, 1] = 1
        r = labels.summarize(y, 0)
        self.assertEqual((r["z"], r["z_a"], r["z_b"], r["valid"]), (0, 1, 1, 44))

    def test_illegal_order(self):
        hits = [dict(id=i) for i in range(1, 5)]
        row = dict(k=2, order_id=1, original_ranks=[2, 1], paragraph_ids=[2, 1])
        labels.validate_order(hits, row)
        for delta in (dict(order_id=0), dict(original_ranks=[1, 1]), dict(original_ranks=[1, 3]),
                      dict(paragraph_ids=[1, 2])):
            with self.assertRaises(ValueError):
                labels.validate_order(hits, row | delta)

    def test_integrity(self):
        r = dict(dataset="nq", split="train", qid="001")
        with self.assertRaises(ValueError):
            common.unique([r, r])
        with self.assertRaises(ValueError):
            common.same_keys(["a", "b"], ["a"], "slots")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"lock.json"
            common.seal(path, r)
            self.assertEqual(common.sealed(path), r)
            with self.assertRaises(ValueError):
                common.save(path, {})
            path.chmod(0o600)
            path.write_text("{}")
            with self.assertRaises(ValueError):
                common.sealed(path)

    def test_spec(self):
        self.assertEqual({k: len(v) for k, v in config.COLUMNS.items()},
                         dict(Q=1024, R65=65, R=149, C=6, S=56, D=42))
        self.assertEqual(config.CONTRASTS[0], ("E4", "E0"))
        self.assertEqual(config.GROUPS["E4"], ["Q", "R", "D", "S"])
