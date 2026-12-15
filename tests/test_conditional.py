"""Exact enumeration and public interface checks for the second round."""
import itertools
import unittest

import numpy as np

from experiments.cost_crc.finite_cost import upper
from wafer.conditional import PatternModel, ScoreMapper, product_shares, fit_direct, direct_shares
from wafer.cost_crc import CostCRC, shares, priority, calibrate


class ConditionalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1337)
        self.y = self.rng.binomial(1, .4, size=(80, 3))
        self.p = self.rng.uniform(.01, .99, size=(8, 3))
        self.w = np.array([1., 4., 3.])

    def test_exact_joint(self):
        states = np.array(list(itertools.product([0, 1], repeat=3)))
        model = PatternModel.fit(self.y)
        prior = model.prior
        emp = np.array([(self.y == z).all(1).mean() for z in states])
        product = np.where(states, prior, 1-prior).prod(1)
        probs = np.where(states[None], self.p[:, None], 1-self.p[:, None]).prod(2)
        np.testing.assert_allclose(product_shares(self.p, self.w), probs@shares(states, self.w))
        for mix in (0., .5, .95):
            post = probs*((1-mix)+mix*emp/product)
            post /= post.sum(1, keepdims=True)
            p, q = model.infer(self.p, self.w, mix=mix, block=3)
            np.testing.assert_allclose(p, post@states, atol=1e-13)
            np.testing.assert_allclose(q, post@shares(states, self.w), atol=1e-13)

    def test_degenerate_and_invalid(self):
        model = PatternModel.fit(np.zeros((4, 3)))
        p, q = model.infer(self.p, self.w)
        self.assertTrue(((q > 0) & (q <= p)).all())
        with self.assertRaises(ValueError):
            model.infer(self.p, self.w, mix=1)
        with self.assertRaises(ValueError):
            product_shares(self.p, [.2, .4, .5])
        with self.assertRaises(ValueError):
            PatternModel.fit(self.p)

    def test_direct(self):
        reg = fit_direct(self.rng.random(self.y.shape), self.y, self.w)
        q = direct_shares(reg, self.p)
        self.assertEqual(q.shape, self.p.shape)
        self.assertTrue(((q > 0) & (q <= 1)).all())

    def test_public_rule(self):
        val = self.rng.random(self.y.shape)
        cal = self.rng.random((60, 3))
        labels = self.rng.binomial(1, .5, size=cal.shape)
        for kind in ("slope", "context"):
            model = CostCRC.fit(val, self.y, cal, labels, weights=self.w, miss=self.w*2,
                                alpha=.08, mapping=kind)
            mapper = ScoreMapper.fit(val, self.y, context=kind == "context")
            values = priority(mapper.predict(cal), self.w, self.w*2)
            ref = calibrate(values, labels, self.w, .08, floor=0)
            pred = ref.predict(priority(mapper.predict(self.p), self.w, self.w*2))
            np.testing.assert_array_equal(model.predict(self.p), pred)
            np.testing.assert_array_equal(model.predict(self.p[:1]), pred[:1])
        with self.assertRaises(ValueError):
            CostCRC.fit(val, self.y, cal, labels, weights=self.w, miss=2., mapping="bad")

    def test_expected_cost_bound_discrete(self):
        # One binary label. State 0 at p=.10, state 1 at p=.35, both equally likely.
        # Exact deployment distribution over both thresholds by multinomial enumeration.
        from scipy.stats import multinomial
        p = np.array([[.10], [.35]])
        d = 1 - 2*p
        v = d/p
        alpha = .10
        # Never report in state 0. Randomize in state 1 with probability (.225-.10)/.175.
        optimal_increment = (.225-alpha)*d[1, 0]/p[1, 0]
        for n in (12, 60, 160):
            info = upper(v, p, p, 1., alpha, n)
            a, b = np.triu_indices(n+1)
            counts = np.column_stack((a, b-a, n-b))
            law = multinomial.pmf(counts, n=n, p=[.05, .175, .775])
            allowed = (n+1)*alpha-1
            inc = .5*(d[0, 0]*(a > allowed)+d[1, 0]*(b > allowed))
            self.assertAlmostEqual(law.sum(), 1.)
            self.assertLessEqual(law@inc-optimal_increment, info["bound"]+1e-10)
