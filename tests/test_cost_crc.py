"""Model-free checks, including an exact leave-one-out finite population."""
import unittest
import numpy as np

from wafer.cost_crc import CostCRC, calibrate, fit_mapper, probabilities, priority, shares
from experiments.cost_crc.run import paths
from experiments.cost_crc.oracle import experiment


class TestCostCRC(unittest.TestCase):
    def test_end_to_end(self):
        rng = np.random.default_rng(202)
        v, a, t = (rng.random((n, 4)) for n in (90, 150, 25))
        z, y = (rng.random(p.shape) < p for p in (v, a))
        w = np.arange(1., 5.)
        fitted = CostCRC.fit(v, z, a, y, weights=w, miss=2*w, alpha=.08)
        mapper = fit_mapper(v, z)
        d = priority(probabilities(mapper, a), w, 2*w)
        cut = calibrate(d, y, w, .08, floor=0.).threshold
        expected = priority(probabilities(mapper, t), w, 2*w) <= cut
        w[:] = 5  # later changes to the caller's array must not affect predictions
        np.testing.assert_array_equal(fitted.predict(t), expected)

    def test_loss(self):
        y = [[0, 0, 0], [0, 1, 0], [1, 1, 0]]
        np.testing.assert_allclose(shares(y, [1, 3, 5]), [[0, 0, 0], [0, 1, 0], [.25, .75, 0]])
        np.testing.assert_allclose(shares(y, [1, 3, 5]), shares(y, [2, 6, 10]))

    def test_priority_and_economic_floor(self):
        rng = np.random.default_rng(8)
        p = rng.uniform(.01, .99, (200, 3))
        w = np.array([1., 2., 4.])
        fp = np.array([2., 1., 3.])
        delta = fp * (1-p) - 10*w*p
        d = priority(p, w, 10*w, fp)
        np.testing.assert_array_equal(d <= 0, delta <= 0)
        np.testing.assert_allclose(d, priority(p, w*2, 10*w, fp))
        y = rng.random(p.shape) < p
        loose = calibrate(d, y, w, .3, floor=0)
        tight = calibrate(d, y, w, .01, floor=0)
        self.assertLessEqual(0, loose.threshold)
        self.assertLessEqual(loose.threshold, tight.threshold)
        self.assertTrue((tight.predict(d) | (delta > 0)).all())

    def test_ties_empty_and_unseen(self):
        v = np.array([[3, 2], [3, 4], [1, 3]])
        y = np.array([[1, 0], [1, 0], [0, 0]])
        rule = calibrate(v, y, 1, .5)
        self.assertEqual(rule.threshold, 3)
        self.assertEqual(rule.predict(v).sum(), 5)
        self.assertTrue(calibrate(v, y, 1, .24).predict([[1000, 1000]]).all())
        self.assertEqual(calibrate(v, y*0, 1, .25, floor=0).threshold, 0)
        self.assertFalse(calibrate(v, y*0, 1, .25).predict(v).any())

    def test_brute_force_threshold(self):
        rng = np.random.default_rng(2026)
        for n in (8, 100):
            for _ in range(15):
                v = rng.integers(-4, 6, (n, 4))
                y = rng.random(v.shape) < .4
                w = [1, 2, 3, 4]
                for alpha in (.15, .31, .68):
                    for floor in (-np.inf, 0.):
                        rule = calibrate(v, y, w, alpha, floor=floor)
                        feasible = [u for u in np.unique(np.append(v, floor)) if u >= floor and
                                    (1 + (shares(y, w) * (v > u)).sum()) <= (n+1)*alpha]
                        self.assertEqual(rule.threshold, min(feasible))

    def test_exchangeable_leave_one_out(self):
        rng = np.random.default_rng(17)
        for _ in range(25):
            n = 20
            p = rng.integers(1, 10, (n, 3)) / 10
            y = rng.random(p.shape) < .3
            v = priority(p, [1, 3, 2], 2)
            loss = shares(y, [1, 3, 2])
            for alpha in (.02, .05, .2, .3):
                total = 0.
                for i in range(n):
                    keep = np.arange(n) != i
                    rule = calibrate(v[keep], y[keep], [1, 3, 2], alpha, floor=0)
                    total += (loss[i] * ~rule.predict(v[i:i+1])).sum()
                self.assertLessEqual(total / n, alpha + 1e-12)

    def test_mapper_and_bad_inputs(self):
        x = np.array([[0., 1.], [.6, .8], [.1, .5]])
        y = x > .5
        mapper = fit_mapper(x, y)
        p = probabilities(mapper, x)
        self.assertTrue(((p > 0) & (p < 1)).all())
        with self.assertRaises(ValueError):
            calibrate(x, y, [1, 0], .1)
        with self.assertRaises(ValueError):
            calibrate(x, y, 1, 0.)
        with self.assertRaises(ValueError):
            calibrate(x, y, 1, .5).predict([[1.]])
        with self.assertRaises(ValueError):
            calibrate(x, y, 1, .5).predict([[np.nan, 0]])
        with self.assertRaises(ValueError):
            fit_mapper(x, x)
        with self.assertRaises(ValueError):
            priority(x, [1, 2], 10)

    def test_path_comparators(self):
        p = np.array([[.3, .8], [.04, .5], [.7, .09]])
        w = np.array([1., 2.])
        path = np.array([[.7, .9], [.3, .5], [.3, .1], [0., 0.]])
        variants = paths(p, p, w, 10*w, path)
        for j, cut in enumerate(path):
            np.testing.assert_array_equal(variants["WorkPath"][0] <= j, p >= cut)
        economic = variants["Economic"][0] <= 0
        for method in ("CostCRC", "EconomicShared", "Unnormalized"):
            d, floor, _ = variants[method]
            np.testing.assert_array_equal(d <= floor, economic)
        for cut in (.1, .3, .6):
            np.testing.assert_array_equal(variants["EconomicShared"][0] <= -cut,
                                          economic | (p >= cut))

    def test_oracle_cost_inequality(self):
        frame = experiment(repeats=3)
        cost_rules = frame[frame.method != "Shared"]
        self.assertTrue((cost_rules.gap <= cost_rules.upper + 1e-10).all())
        feasible = frame[frame.risk <= frame.alpha]
        self.assertGreater(len(feasible), 0)
        self.assertTrue((feasible.gap >= -1e-10).all())
