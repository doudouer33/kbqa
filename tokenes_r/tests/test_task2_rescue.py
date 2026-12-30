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


class Features(unittest.TestCase):
    def test_score_blocks(self):
        from tokenes_r.experiments.task2_rescue.features import scores
        r, r65 = scores(np.stack([np.ones(64), 100.-np.arange(64)]))
        np.testing.assert_allclose(r65[0], [1]+[0]*63+[np.log(64)], atol=1e-14)
        np.testing.assert_allclose(r65[1, 1:-1], 1.)
        np.testing.assert_allclose(r[1, 128:134], [100., 0., 0., 99.5, .5, -1.])
        np.testing.assert_allclose(r[:, 64:128], r65[:, 1:])
        self.assertTrue(np.isfinite(scores(np.r_[9000, np.zeros(63)][None, :])[0]).all())

    def test_corpus(self):
        from tokenes_r.experiments.task2_rescue.features import corpus
        self.assertTrue(np.array_equal(corpus([], 3), np.zeros(6)))
        self.assertTrue(np.allclose(corpus([0, 3], 3),
                                    [2, .5, 1+np.log(2), np.log(2), 1, 1+np.log(4)]))

    def test_semantics_structure_and_leakage(self):
        from tokenes_r.experiments.task2_rescue.features import (
            project, documents, structure, semantic, scores, terms, corpus)
        q = dict(question="Who alpha beta? alpha", answers=["A"], gold_titles=["X"])
        hits = [dict(title="River alpha", text="x", article_id="a", score=3.),
                dict(title="beta", text="the river", article_id="b", score=2.),
                dict(title="beta", text="the river", article_id="b", score=1.)]
        record = dict(hits=hits+[dict(title="title", text="x", article_id="b", score=1.)]*61)
        a = project(q, record)
        b = project(dict(q, answers=["changed"], gold_titles=None, acc=1, z=0),
                    dict(record, prediction="changed", tokens=123, status="changed"))
        self.assertEqual(a, b)
        self.assertEqual(len(documents({0: a})[0]), 3)
        self.assertEqual(terms("ＴＨＥ a Be 7 12 name name does"), ["7", "12", "name", "name"])
        h = np.eye(64)
        h[2] = h[1]
        s = structure(*a, h)
        np.testing.assert_allclose(s[:8], [.5, .5, .5, 0., 1., 0., 0., 0.])
        np.testing.assert_allclose(s[8:16], [1., 1., .5, .5, 1., 0., 0., 1.])
        np.testing.assert_allclose(s[16:24], [1., 1., 0., .5, .5, 1/6, .5, 2/3])
        self.assertEqual(structure("the a", a[1], h)[8:12], [0., 0., 0., 0.])
        np.testing.assert_allclose(semantic(h[1], h)[6:12], [1., .5, .5, 0., .5, -1.])
        def all_features(projected):
            return np.r_[h[1], scores(np.array([[p.score for p in projected[1]]]))[0][0],
                         corpus([0, 1], 5), semantic(h[1], h), structure(*projected, h)]
        np.testing.assert_array_equal(all_features(a), all_features(b))

    def test_shard_hash(self):
        from tokenes_r.experiments.task2_rescue.encode import content_hash, validate_shard
        x = np.zeros((2, 1024), np.float32)
        x[:, 0] = 1
        ix = np.arange(2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"shard.npz"
            common.savez(path, ix=ix, vectors=x, signature="a", meta="{}", checksum=content_hash(x, ix))
            validate_shard(path, "a", ix)
            with self.assertRaises(ValueError):
                validate_shard(path, "b", ix)
            with self.assertRaises(ValueError):
                validate_shard(path, "a", ix[::-1])


class Training(unittest.TestCase):
    def test_partition(self):
        from tokenes_r.experiments.task2_rescue.train import partition
        f = np.array([0, 0, 1, 1, -1, -1])
        closed = np.array([0, 1, 1, 0, 0, 1])
        a, b = partition(f, closed, 0)
        np.testing.assert_array_equal(a, [3, 4])
        np.testing.assert_array_equal(b, [0])
        self.assertTrue(set(a).isdisjoint(b))

    def test_train_only(self):
        from tokenes_r.experiments.task2_rescue.train import scale
        x = np.array([[1., 2.], [3., 2.], [2., 13.]])
        a = scale(x, [0, 1], [2])
        x[2] = [1.e6, 1.e6]
        b = scale(x, [0, 1], [2])
        for j in (0, 2, 3):
            np.testing.assert_array_equal(a[j], b[j])
        np.testing.assert_allclose(b[0], np.array([[-1., 0.], [1., 0.]])/np.sqrt(2))
        self.assertEqual(b[1][0, 1], 0.)

    def test_shuffle(self):
        from tokenes_r.experiments.task2_rescue.train import shuffle
        keys = np.array([("a" if i < 22 else "b", "s", f"{i:02d}") for i in range(24)])
        batch = np.array(["old"]*11+["added"]*12+["old"])
        ix = np.arange(len(batch))
        donor, singles = shuffle(ix, keys, batch, np.arange(len(batch)), np.random.default_rng(42))
        self.assertEqual(singles, 2)
        self.assertTrue((donor[:22] != ix[:22]).all())
        np.testing.assert_array_equal(keys[donor, 0], keys[:, 0])
        np.testing.assert_array_equal(batch[donor], batch)


class Statistics(unittest.TestCase):
    def test_pair_ties_single_class(self):
        from tokenes_r.experiments.task2_rescue.stats import metrics, weights
        ds = np.array(["a"]*4+["b"]*2)
        fold = np.array([0, 0, 0, 0, 1, 1])
        y = np.array([0, 0, 1, 1, 0, 0])
        w = weights(ds, fold, y, reps=12)
        np.testing.assert_array_equal(w[:, :2].sum(1), 2)
        result = metrics(y, np.full(6, .3), ds, fold, w)
        np.testing.assert_allclose(result["within"], .5)
        np.testing.assert_allclose(result["pairs"], 4.)
        np.testing.assert_allclose(result["f1"], 0.)
        np.testing.assert_allclose(result["ap"], 1/3)
        empty = metrics(y[-2:], np.ones(2), ds[-2:], fold[-2:], w[:, -2:])
        for k in ("within", "auroc", "ap"):
            self.assertTrue(np.isnan(empty[k]).all())

    def test_paired_weighted_ranking(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        from tokenes_r.experiments.task2_rescue.stats import metrics, weights, interval
        ds = np.array(["a"]*4+["b"]*3)
        fold = np.zeros(7)
        y = np.array([0, 1, 0, 1, 0, 0, 1])
        p = np.array([.1, .2, .1, .9, .6, .8, .4])
        w = weights(ds, fold, y, reps=11)
        a = metrics(y, p, ds, fold, w)
        b = metrics(y, p, ds, fold, w)
        self.assertEqual(interval(a["within"]-b["within"])["high"], 0.)
        self.assertAlmostEqual(a["within"][0], 4/6)
        for i, row in enumerate(w):
            ix = np.repeat(np.arange(len(y)), row)
            self.assertAlmostEqual(a["ap"][i], average_precision_score(y[ix], p[ix]))
            self.assertAlmostEqual(a["auroc"][i], roc_auc_score(y[ix], p[ix]))


class Evidence(unittest.TestCase):
    def test_missing_and_partial(self):
        from tokenes_r.experiments.task2_rescue.p0 import level
        result = level(np.array([0, 0, 1, 2, -1]), np.array([0, 2, 2, 2, -1]))
        np.testing.assert_array_equal(result, [-1, 0, 1, 2, -1])

    def test_all_hits_not_first_only(self):
        from tokenes_r.experiments.task2_rescue.p0 import bin_and_gap
        ids = np.array([1, 0, 1, 2])
        self.assertEqual(bin_and_gap(ids, [2, 3, 4, 1]), (1, 1))
        self.assertEqual(bin_and_gap(ids, [1, 3, 2, 4]), (0, 2))
        self.assertEqual(bin_and_gap(ids, [1, 3, 2]), (0, -1))
        self.assertEqual(bin_and_gap(np.zeros(4), [1, 2, 3, 4]), (-1, -1))

    def test_paired_means(self):
        from tokenes_r.experiments.task2_rescue.p0 import paired_bins
        y = np.array([[0, 1, 0, 1], [1, 1, 1, 0]])
        bins = np.array([[0, 0, 1, 2], [1, 1, 1, 2]])
        a, b, both, flip = paired_bins(y, bins == 0, bins == 1)
        self.assertEqual(a[0]-b[0], .5)
        self.assertTrue(np.isnan(a[1]))
        np.testing.assert_array_equal(both, [True, False])
        np.testing.assert_array_equal(flip, [True, False])
