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


class IndependentStatistics(unittest.TestCase):
    def test_seeded_draws_and_pair_enumeration(self):
        from tokenes_r.experiments.task2_rescue import verify_metrics as verify
        from tokenes_r.experiments.task2_rescue import stats
        ds = np.repeat(common.DATASETS, 16)
        folds = np.tile(np.repeat([0, 1], 8), 5)
        y = np.tile([0, 0, 1, 0, 1, 1, 1, 1], 10)
        p = np.random.default_rng(41).integers(0, 6, len(ds))/5
        w = stats.weights(ds, folds, y)
        counts = verify.draw_counts(ds, folds, y)
        np.testing.assert_array_equal(counts, w)
        pred = {"test": p, "tied": np.full(len(p), .5)}
        auc, pairs = verify.explicit_pairs(ds, folds, y, pred, counts)
        for i, scores in enumerate(pred.values()):
            main = stats.metrics(y, scores, ds, folds, w)
            secondary = verify.recompute_draws(y, scores, counts)
            for k in secondary:
                np.testing.assert_allclose(main[k], secondary[k], atol=1e-14)
            np.testing.assert_allclose(main["within"], auc["all"][:, i])
            np.testing.assert_array_equal(pairs["all"], 150)
            for name, v in verify.sklearn_points(y, scores).items():
                self.assertAlmostEqual(main[name][0], v)

    def test_calibration_ties(self):
        from tokenes_r.experiments.task2_rescue.evaluate import calibration
        y = np.array([0]*11+[1]*10)
        result = list(calibration(y, np.ones(21)*.6))
        self.assertEqual([r["n"] for r in result], [3]+[2]*9)
        self.assertEqual([r["observed"] for r in result], [0.]*5+[1.]*5)

    def test_shuffle_metric_mean(self):
        from tokenes_r.experiments.task2_rescue import stats
        ds = np.repeat(common.DATASETS, 4)
        fold = np.zeros(len(ds))
        y = np.tile([0, 1, 0, 1], 5)
        w = stats.weights(ds, fold, y, reps=12)
        preds = {method: y*.75 for method in config.GROUPS}
        preds.update({s: np.ones(len(ds))*.25 for s in config.REFERENCES})
        for s in common.SEEDS:
            preds[f"E4-shuffle-{s}"] = y*.4 if s < 52 else 1.-y
        calc, paired = stats.bootstrap(y, preds, ds, fold, w)
        np.testing.assert_allclose(calc["shuffle_mean"]["all"]["within"], .5)
        self.assertEqual(sum(r["primary"] for r in paired), 1)
        diff = next(r for r in paired if r["right"] == "shuffle_mean" and
                    r["metric"] == "within" and r["dataset"] == "all")
        self.assertAlmostEqual(diff["low"], .5)


class IndependentDesign(unittest.TestCase):
    def test_dense_all_prefixes(self):
        from tokenes_r.experiments.task2_rescue import features, verify_design
        rng = np.random.default_rng(801)
        h = rng.normal(size=(64, 32))
        h /= np.linalg.norm(h, axis=1)[:, None]
        q = rng.normal(size=32)
        q /= np.linalg.norm(q)
        hits = [dict(title="Evergreen alpha" if i % 2 else "Laurel",
                     text=("beta Evergreen" if i % 3 else "other") + (" 5" if i % 7 else ""),
                     article_id=str(i % 9), score=100.-i) for i in range(64)]
        text, docs = features.project({"question": "The alpha beta 5"}, {"hits": hits})
        a, b = verify_design.independent_dense(text, hits, h, q)
        np.testing.assert_allclose(a, features.semantic(q, h), atol=1e-14)
        np.testing.assert_allclose(b, features.structure(text, docs, h), atol=1e-14)
        # Deep-only changes cannot affect any earlier block.
        h[32:] *= -1
        np.testing.assert_allclose(a[:-6], features.semantic(q, h)[:-6], atol=1e-14)
        np.testing.assert_allclose(b[:-8], features.structure(text, docs, h)[:-8], atol=1e-14)

    def test_map_and_unseen_dataset(self):
        from tokenes_r.experiments.task2_rescue import train, verify_design
        keys = np.array([("a" if i < 44 else "b", "train", str(i)) for i in range(45)])
        batch = np.array(["original"]*31+["added"]*14)
        ix, lengths = np.arange(len(keys)), np.arange(len(keys)) % 3
        for s in common.SEEDS:
            x, _ = train.shuffle(ix, keys, batch, lengths, np.random.default_rng(s))
            y = verify_design.independent_map(ix, keys, batch, lengths, np.random.default_rng(s))
            np.testing.assert_array_equal(x, y)
        p = train.reference("identity", keys, ix[:-1], ix[-1:], ix % 2)
        self.assertEqual(p[0], .5)

    def test_tiny_logistic_fit_and_reference(self):
        from scipy.special import expit
        from tokenes_r.experiments.task2_rescue import train
        rng = np.random.default_rng(42)
        q = rng.normal(size=(40, 4))
        r = rng.normal(size=(40, 2))
        r[:, 1] = 1
        y = (q[:, 1] > r[:, 0]).astype(int)
        tr, va = np.arange(32), np.arange(32, 40)
        p, obj, stats = train.fit({"Q": q, "R": r}, ["Q", "R"], tr, va, y, (tr, va))
        self.assertEqual(stats["converged"], 1)
        xq = (q[va]-q[tr].mean(0))/q[tr].std(0)/2.
        xr = (r[va, 0]-r[tr, 0].mean())/r[tr, 0].std()/np.sqrt(2.)
        model_p = expit(np.c_[xq, xr, np.zeros(len(va))] @ obj["coef"][0]+obj["intercept"][0])
        np.testing.assert_allclose(p, model_p)
        self.assertEqual(obj["coef"][0, -1], 0.)
        self.assertTrue(np.all(train.reference("constant", [], tr, va, y) == y[tr].mean()))

    def test_sparse_position_contrast(self):
        from tokenes_r.experiments.task2_rescue.stats import interval, ratio
        a = ratio(np.array([1., 0., 0.]), np.array([3., 0., 1.]))
        ci = interval(a)
        self.assertEqual(ci["invalid"], 1)
        self.assertEqual(ci["valid"], 1)
        self.assertEqual(ci["high"], 0.)
        self.assertAlmostEqual(ci["value"], 1./3.)


class ExecutionSafety(unittest.TestCase):
    def test_gpu_opt_in_and_busy_card(self):
        from unittest.mock import patch
        from tokenes_r.experiments.task2_rescue import accelerate
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "2", "HF_HUB_OFFLINE": "1",
                                       "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
            with patch.object(accelerate.subprocess, "check_output") as smi:
                for selection in ("", "2,3", "3", None):
                    with self.assertRaises(ValueError):
                        accelerate.eligible(selection)
                smi.assert_not_called()
                for gpu, app in [("15, 0", "2415"), ("1000, 0", ""), ("15, 20", "")]:
                    smi.side_effect = [f"NVIDIA GeForce RTX 4090, GPU-x, {gpu}, driver", app]
                    with self.assertRaises(ValueError):
                        accelerate.eligible("2")
                smi.side_effect = ["NVIDIA GeForce RTX 4090, GPU-x, 15, 0, driver", ""]
                self.assertEqual(accelerate.eligible("2"), ("NVIDIA GeForce RTX 4090", "GPU-x", "driver"))

    def test_no_mixing_or_reordering(self):
        from tokenes_r.experiments.task2_rescue import encode
        with tempfile.TemporaryDirectory() as folder:
            x = np.eye(2, 1024, dtype=np.float32)
            ix = np.array([18, 19])
            path = Path(folder)/"shard.npz"
            common.savez(path, ix=ix, vectors=x, signature="CPU", checksum=encode.content_hash(x, ix),
                         meta="{}")
            v, _ = encode.validate_shard(path, "CPU", ix)
            np.testing.assert_array_equal(v, x)
            with self.assertRaises(ValueError):
                encode.validate_shard(path, "GPU", ix)
            with self.assertRaises(ValueError):
                encode.validate_shard(path, "CPU", ix[::-1])
