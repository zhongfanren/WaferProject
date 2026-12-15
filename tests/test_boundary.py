"""Third-round numerical guarantees and edge cases."""
import itertools
import unittest
from fractions import Fraction

import numpy as np
from scipy.integrate import quad
from scipy.stats import binom, beta

from wafer.cost_crc import (CostCRC, calibrate, calibrate_confident,
                            joint_budget, shares, _with_budget)
from experiments.cost_crc.local_cost import crossing, inclusion, fractional_optimum
from experiments.cost_crc.continuous import continuous, F, L, TAU, HALF, ALPHA
from experiments.cost_crc.boundary import sweep, metrics, exchange, WEIGHTS


class TestBoundary(unittest.TestCase):
    def test_clearance(self):
        self.assertLess(joint_budget(2994, .001, .05), 0)
        self.assertGreaterEqual(joint_budget(2995, .001, .05), 0)
        for n in [100, 500, 2775, 10000]:
            for a in [.001, .005, .2]:
                b = joint_budget(n, a, .05)
                self.assertLessEqual(b, (n+1)*a-1 + 1e-12)
                if b < 0:
                    continue
                x = b/n
                kl = x*np.log(x/a) + (1-x)*np.log((1-x)/(1-a))
                self.assertGreaterEqual(n*kl, -np.log(.05)-1e-9)
                # Continuous uniform one-label scores with all positives:
                # failure probability of the order statistic is exactly this CDF.
                self.assertLessEqual(binom.cdf(int(b), n, a), .05)
        for delta in (0, 1, -1, np.nan):
            with self.assertRaises(ValueError):
                joint_budget(2775, .005, delta)

    def test_ties_and_containment(self):
        rng = np.random.default_rng(76)
        d = rng.integers(-10, 100, (200, 3))
        y = rng.uniform(size=d.shape) < .3
        v = np.vstack([d, [1e4]*3])
        for a in [.001, .01, .05, .2]:
            std = calibrate(d, y, [1, 3, 2], a, floor=0.)
            cert = calibrate_confident(d, y, [1, 3, 2], a)
            self.assertTrue((~std.predict(v) | cert.predict(v)).all())
            if joint_budget(len(y), a, .05) < 0:
                self.assertTrue(cert.predict(v).all())

    def test_public_api_fallback(self):
        x = np.array([[.2, .8], [.1, .1], [.9, .3], [.7, .8]])
        y = x > .5
        safe = CostCRC.fit(x, y, x[::-1], y[::-1], weights=1., miss=10, delta=.05)
        self.assertTrue(safe.predict([[.1, .05]]).all())

    def test_sweep(self):
        rng = np.random.default_rng(26)
        d = rng.integers(-10, 100, (120, 8))
        y = rng.random(d.shape) < .4
        u = rng.random((99, 8)) < .5
        t = rng.integers(-10, 100, u.shape)
        mass = shares(u, WEIGHTS)
        bounds = [-1., 0., 4.12, 28.5, 1000.]
        r, c = sweep(d, shares(y, WEIGHTS), t, u, mass, bounds)
        for j, b in enumerate(bounds):
            rule = _with_budget(d, y, WEIGHTS, b, 0.)
            pred = rule.predict(t)
            m = metrics(pred, u, mass)
            self.assertAlmostEqual(m["risk"], r[j])
            self.assertAlmostEqual(m["cost"], c[j])
            diff = exchange(pred, ~pred, u, mass, np.ones_like(t))
            ref = metrics(~pred, u, mass)
            self.assertAlmostEqual(diff["cost_diff"], m["cost"]-ref["cost"])
            self.assertAlmostEqual(diff["risk_diff"], m["risk"]-ref["risk"])

    def test_crossing_by_enumeration(self):
        p = np.array([.5, .2, .3])
        samples = np.array(list(itertools.product(range(3), repeat=5)))
        law = p[samples].prod(1)
        for limit in range(-1, 12):
            actual = law[samples.sum(1) > limit].sum()
            lower, approx, upper = crossing(p, 5, limit)
            self.assertLessEqual(lower, actual+1e-10)
            self.assertGreaterEqual(upper, actual-1e-10)
            self.assertAlmostEqual(approx, actual)

    def test_inclusion_matches_all_samples(self):
        # Includes a tied entry, empty map and two labels on one map.
        v = np.array([[-1., 1.], [1., 2.]])
        states = np.array([[0, 0], [1, 1], [0, 1]])
        mass = np.array([[.4, .3, .3], [.1, .45, .45]])
        w = np.array([1., 2.])
        exp = np.zeros_like(v)
        for sample in itertools.product(range(mass.size), repeat=3):
            i, j = np.divmod(sample, len(states))
            rule = calibrate(v[i], states[j], w, .375, floor=0.)
            exp += rule.predict(v)*np.prod(mass[i, j]/len(v))
        lo, calc, hi = inclusion(v, mass, states, w, 3, Fraction(3,8))
        np.testing.assert_allclose(calc, exp)
        self.assertTrue(((lo <= exp+1e-10) & (exp <= hi+1e-10)).all())

    def test_dual_and_fractional(self):
        d = np.array([[.3, .6], [-.2, .5]])
        q = np.array([[.2, .3], [.4, 0.]])
        a = .2
        opt, lam = fractional_optimum(d, q, a)
        self.assertAlmostEqual(lam, 1.5)
        self.assertAlmostEqual((q*(1-opt)).sum()/2, a)
        for x in itertools.product(range(2), repeat=4):
            pred = np.reshape(x, d.shape)
            regret = (d*(pred-opt)).sum()/2
            local = (np.abs(d-lam*q)*np.abs(pred-opt)).sum()/2
            balance = lam*(a-(q*(1-pred)).sum()/2)
            self.assertAlmostEqual(regret, local+balance)

    def test_continuous_against_quadrature(self):
        n = 95
        ref = continuous(n)
        dist = beta(8, 88)
        def integrate(fun):
            return quad(lambda r: dist.pdf(r)*fun(min(r,F*L)), 0, 1,
                        points=[F*L, ALPHA, ALPHA-HALF*F, ALPHA+HALF*F])[0]
        self.assertAlmostEqual(ref["risk"], integrate(lambda r: r))
        self.assertAlmostEqual(ref["local"], integrate(lambda r: (r-ALPHA)**2/(2*F)))
        self.assertAlmostEqual(ref["near_increment"],
                               integrate(lambda r: F*HALF*max(0, HALF-abs(L-r/F-TAU))))
        self.assertAlmostEqual(continuous(24575)["scaled"], 1.375, places=3)
