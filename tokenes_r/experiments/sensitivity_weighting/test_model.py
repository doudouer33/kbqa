import unittest
import numpy as np
from ...routing.ordinal import objective as original
from ...labels.budget import group
from .model import normalize, objective, sensitivity, weights


class TestWeight(unittest.TestCase):
    def test_groups(self):
        bank = np.broadcast_to(np.arange(8), (1, 8, 8))
        a, b = group(bank), group(bank, True)
        np.testing.assert_array_equal(a[:, :3], b[:, :3])
        np.testing.assert_array_equal(a[0, 2], [0, 1, 0, 1])
        for j in range(3, 8):
            np.testing.assert_array_equal(a[0, j], np.arange(4))
            np.testing.assert_array_equal(b[0, j], np.arange(4, 8))

    def test_types(self):
        obs = np.zeros((4, 8, 4))
        obs[1:3] = 1
        obs[2, 4, :2] = 0
        obs[3, 5, 0] = 1
        kind, s = sensitivity(obs)
        np.testing.assert_array_equal(kind, list('ABCD'))
        np.testing.assert_equal(s, [0, 0, .5, .25])
        for m, target in zip(['E1','E2','E3'], [[0,1,1,1],[0,0,1,1],[0,0,.5,.25]]):
            np.testing.assert_equal(weights(m, 0, kind, s), target)
            np.testing.assert_equal(weights(m, 1, kind, s), np.ones(4))

    def test_objective(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(9, 6))
        z = np.r_[rng.normal(size=6), -2., rng.uniform(.4, 1.2, 6)]
        y = rng.integers(8, size=9)
        w = normalize(np.array([0., .1, 1., 0., .5, .2, 1., .3, .1]))
        for soft in [None, rng.dirichlet(np.ones(8), size=9)]:
            args = x, y, soft
            np.testing.assert_equal(objective(z, *args, np.ones(9)), original(z, *args))
            val, grad = objective(z, *args, w)
            # Each single-question reference includes one copy of the penalty.
            reg = np.r_[.5*z[:-7]@z[:-7], z[:-7], np.zeros(7)]
            expected = reg.copy()
            for i in np.flatnonzero(w):
                a, g = original(z, x[[i]], y[[i]], None if soft is None else soft[[i]])
                expected += w[i]*(np.r_[a,g]-reg)
            np.testing.assert_allclose(np.r_[val,grad], expected, atol=1e-12)
            def f(p):
                return objective(p, *args, w)[0]
            fd = [(f(z+h)-f(z-h))/2e-5 for h in np.eye(len(z))*1e-5]
            np.testing.assert_allclose(grad, fd, atol=1e-7, rtol=1e-7)
