import unittest
from importlib.util import find_spec

import numpy as np

from tokenes_r.baselines.budgets import comparisons, dataset_policies, route


class Matching(unittest.TestCase):
    def test_no_heldout_accuracy(self):
        ds = np.repeat(['a', 'b'], 10)
        train = np.arange(20) % 5 != 0
        cost = np.arange(1, 21)[:, None] + np.arange(8)
        acc = np.random.default_rng(42).random(cost.shape)
        before = dataset_policies(ds, cost, acc, train)
        acc[~train] = 1
        np.testing.assert_equal(before, dataset_policies(ds, cost, acc, train))
        p = np.tile(np.linspace(.9, .1, 7), (20, 1))
        data = dict(dataset=ds, fold=np.arange(20)%5, tokens=cost, acc=acc,
                    L1_p=p, L5_p=p, L6_p=p)
        self.assertEqual(route(p, .5)[0].argmax(), 3)
        for policy in comparisons(data, .5).values():
            np.testing.assert_allclose(policy.sum(1), 1)
            self.assertAlmostEqual((policy*cost).sum(), cost[:, 3].sum())


@unittest.skipUnless(find_spec('scipy'), 'G2 uses the CPU scipy environment')
class Pilot(unittest.TestCase):
    def test_groups_and_bootstrap(self):
        from tokenes_r.labels.budget import bootstrap, group, robust, single
        y = np.zeros((2, 8, 8))
        y[0, 2, 1] = 1
        y[0, 3, :3] = 1
        y[0, 5, 4:] = 1
        np.testing.assert_equal(single(y), [3, 0])
        np.testing.assert_equal(single(y, True), [2, 0])
        np.testing.assert_equal(robust(group(y)), [3, 0])
        np.testing.assert_equal(robust(group(y, True)), [5, 0])
        soft = bootstrap(group(y))
        np.testing.assert_equal(soft, bootstrap(group(y)))
        np.testing.assert_allclose(soft.sum(1), 1)
        self.assertEqual(soft[1, 0], 1)

    def test_standard_deviation_vs_se(self):
        from tokenes_r.labels.budget import dars, robust
        obs = np.zeros((1, 8, 4))
        obs[0, 3, :3] = 1
        _, prob = dars(obs, np.ones((1, 8, 8)))
        self.assertAlmostEqual(np.log(prob[0, 3]/prob[0, 0]), .5)
        obs[0, 2] = [0, 1, 0, 1]
        self.assertEqual(robust(obs)[0], 3)

    def test_folds_and_gradient(self):
        from scipy.optimize import check_grad
        from tokenes_r.routing.ordinal import folds, objective
        ds = np.repeat(np.arange(5), 200)
        split = folds(ds)
        for d in range(5):
            np.testing.assert_equal(np.bincount(split[ds==d]), [40]*5)
        args = (np.eye(8), np.arange(8), np.ones((8, 8))/8)
        err = check_grad(lambda p: objective(p, *args)[0], lambda p: objective(p, *args)[1],
                         np.r_[np.ones(8), -2., np.ones(6)])
        self.assertLess(err, 1e-4)
