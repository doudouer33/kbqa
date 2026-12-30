"""Synthetic scope, ordering and loss tests. No pilot artifacts required."""
import unittest

import numpy as np
import torch

from tokenes_r.experiments.rescue_p23.common import CFG, SLOTS
from tokenes_r.experiments.rescue_p23.logistic import multiple, task_mask
from tokenes_r.experiments.rescue_p23.model import (Rescue, learn, losses,
                                                  pair_fraction, pair_loss, tensors)
from tokenes_r.experiments.rescue_p23.positions import covariates, derangement
from tokenes_r.experiments.rescue_p23.train import split


class PositionTests(unittest.TestCase):
    def test_control_destroys_alignment(self):
        for k in (1, 2, 4, 8, 16, 32, 64):
            a = derangement(k, np.random.default_rng(8))
            np.testing.assert_array_equal(np.sort(a), np.arange(k))
            if k > 1:
                self.assertTrue((a != np.arange(k)).all())

    def test_position_values(self):
        orders = np.array([[0, 1, 2], [2, 1, 0]])
        x = covariates(orders, np.array([.9, .4, .1]), np.array([1, 2, 3]), 0, 2, .25)
        self.assertEqual(x.shape, (2, len(CFG["positions"])))
        np.testing.assert_allclose(x[:, 1], [1/6, 5/6])
        np.testing.assert_allclose(x[:, 4], [1/12, 11/12])
        np.testing.assert_allclose(x[:, 2], 1/6)
        np.testing.assert_allclose(x[:, 3], .9)
        np.testing.assert_allclose(x[:, 15], 2/3)
        self.assertTrue(x[0, 8] > 0 > x[1, 8])
        self.assertTrue(x[0, 9] < 0 < x[1, 9])
        with self.assertRaises(ValueError):
            covariates(np.array([[0, 0]]), np.array([.1, .2]), np.ones(2), 1, None, 0)

    def test_order_invariance(self):
        torch.manual_seed(1)
        model = Rescue(5).eval()
        inputs = (torch.randn(3, 5), torch.randn(3, 7, 17))
        pos = torch.randn(3, 7, 4, len(CFG["positions"]))
        x, s, t = model(*inputs, pos)
        y, w, u = model(*inputs, pos.flip(2))
        self.assertTrue(torch.equal(s, w))
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(x, model(inputs[0])[0]))
        torch.testing.assert_close(t, u.flip(2))


class LossTests(unittest.TestCase):
    def setUp(self):
        self.y = torch.tensor([[[1., -1, -1, -1], [1., 0, -1, -1], [0., 1, 1, 1]],
                               [[0., -1, -1, -1], [0., 0, -1, -1], [1., 1, 1, 1]]])
        self.t = torch.zeros_like(self.y)
        self.s = torch.zeros(2, 3)
        self.z = torch.tensor([0., 1.])

    def test_singletons_and_no_pairs(self):
        val = pair_loss(self.t, self.y)
        np.testing.assert_allclose(val, [np.log(2), 0])
        self.assertEqual(pair_fraction(self.y), .5)
        components = losses("M3", (self.z, self.s, self.t), self.z, self.y, .5)
        self.assertAlmostEqual(float(components[5]), np.log(2), places=6)
        self.assertAlmostEqual(float(components[4]), (.25+.1875)/4, places=6)
        self.assertAlmostEqual(float(components[2]), np.log(2), places=6)
        self.assertEqual(losses("M3", (self.z, self.s, self.t), self.z, self.y*0, 0)[5], 0)

    def test_all_pairs_and_direction(self):
        t = torch.arange(24).reshape(2, 3, 4).float()
        t[0, 1, 0] += 3
        result = pair_loss(t, self.y).numpy()
        manual = (np.logaddexp(0, -2)+np.logaddexp(0, [-1, -2, -3]).mean())/2
        np.testing.assert_allclose(result, [manual, 0], rtol=1e-6)
        self.assertLess(result[0], pair_loss(-t, self.y)[0].item())

    def test_padding_has_no_effect_or_gradient(self):
        for m in ("M2", "M3", "M3-noRank", "M4"):
            t = self.t.clone().requires_grad_()
            c = losses(m, (self.z, self.s, t), self.z, self.y, .5)
            c[0].backward()
            self.assertFalse(t.grad[self.y == -1].any())
            t = torch.where(self.y < 0, 9., t)
            torch.testing.assert_close(c, losses(m, (self.z, self.s, t), self.z, self.y, .5))

    def test_direct_is_budget_balanced(self):
        self.s[:, 0] = 3.
        c = losses("M2", (self.z, self.s, self.t), self.z, self.y)
        expected = (np.logaddexp(0, [-3., 3.]).mean()+2*np.log(2))/3
        self.assertAlmostEqual(c[3].item(), expected, places=6)

    def test_distinct_gradients(self):
        grads = []
        for m in ("M2", "M3-noRank", "M3"):
            t = self.t.clone().requires_grad_()
            c = losses(m, (self.z, self.s, t), self.z, self.y, .5)
            c[0].backward()
            grads.append(t.grad)
        self.assertFalse(torch.allclose(grads[0], grads[1]))
        self.assertFalse(torch.allclose(grads[1], grads[2]))


class ScopeTests(unittest.TestCase):
    def test_inner_validation_never_new(self):
        data = dict(fold=np.r_[np.arange(1000) % 5, np.full(1000, -1)],
                    closed=np.r_[np.zeros(671), np.ones(329), np.zeros(614), np.ones(386)],
                    keys=np.array([[str(i//200), "train", str(i)] for i in range(2000)]),
                    z=np.arange(2000) % 2)
        for f in range(5):
            tr, test, fit, val = split(data, 42, f)
            self.assertTrue((val < 1000).all())
            self.assertTrue((test < 1000).all())
            self.assertEqual(len(np.intersect1d(fit, val)), 0)
            self.assertEqual(len(np.intersect1d(test, tr)), 0)
            np.testing.assert_array_equal(np.union1d(val, fit), tr)
            self.assertFalse(data["closed"][tr].any())

    def test_train_only_standardization_and_query_only(self):
        data = {"Q": np.arange(48).reshape(12, 4).astype(float)}
        params = learn(data, np.arange(8), "Q-only")
        data["Q"][8:] += 900
        for k, v in learn(data, np.arange(8), "Q-only").items():
            np.testing.assert_array_equal(params[k], v)
        x = tensors(data, np.arange(8, 12), params, "Q-only", True)
        self.assertEqual(list(x), ["x"])
        self.assertEqual(x["x"].max(), 5)

    def test_a_positions_only(self):
        rng = np.random.default_rng(1)
        data = {key: rng.normal(size=(10, 5)) for key in CFG["blocks"]}
        data["positions"] = rng.normal(size=(10, 2, 7, 4, 18))
        params = learn(data, np.arange(6), "M4")
        for j, size in enumerate(SLOTS):
            np.testing.assert_allclose(params["pos_mu"][j, 0],
                                       data["positions"][:6, 1, j, :size].mean((0, 1)))
        self.assertEqual(list(tensors(data, [9], params, "M3")), ["x"])

    def test_conditional_subsets(self):
        masks = task_mask(np.arange(4), np.array([0, 0, 1, 1, 0]), np.array([1, 0, -1, -1, 1]))
        np.testing.assert_array_equal(masks["c"], [0, 1, 2, 3])
        np.testing.assert_array_equal(masks["a"], [0])
        np.testing.assert_array_equal(masks["b"], [2, 3])
        labels = np.array([[0, 0], [0, 1]])
        data = {"Q": np.array([[1., 2.], [2., 3.], [10., 20.]])}
        out = multiple(data, "Q", [0, 1], [2], labels)
        self.assertEqual(out["p"][0, 0], 0.)
        np.testing.assert_allclose(out["Q_mu"], [1.5, 2.5])
