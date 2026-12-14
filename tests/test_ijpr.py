"""Exercise risk and capacity calibration with synthetic records only."""
import unittest

import numpy as np
from scipy.stats import binom

from ijpr.policy import Scenario, caps, evaluate, limit
from ijpr.ranks import Plan, calibrate


class TestReviewPolicy(unittest.TestCase):
    def test_count_limits(self):
        for n in (100, 2153, 2775):
            for target in (0.005, 0.1):
                k = limit(n, target, 0.025)
                self.assertLessEqual(binom.cdf(k, n, target), 0.025)
                self.assertGreater(binom.cdf(k + 1, n, target), 0.025)
        self.assertEqual(caps(Scenario(), 2153), (4, 187))
        self.assertEqual(caps(Scenario(), 2775), (6, 246))

    def test_review_boundary_excluded_from_second_stage(self):
        p = np.array([[.5], [.4], [.3], [.2], [.1]])
        y = np.ones_like(p, dtype=bool)
        u = np.arange(5) / 5
        rule = calibrate(p, y, u, Plan(1, 2, 3, 1))
        self.assertEqual(rule.threshold, .3)
        pred, review = rule.apply(p, u)
        np.testing.assert_array_equal(review, [True, False, False, False, False])
        np.testing.assert_array_equal(pred[:, 0], [True, True, True, False, False])

    def test_ties_and_no_allowance(self):
        p = np.full((10, 8), .25)
        y = np.zeros_like(p, dtype=bool)
        u = np.arange(10) / 10
        for k in (0, 4):
            rule = calibrate(p, y, u, Plan(10, k, 0, 10))
            pred, review = rule.apply(p, u)
            self.assertTrue(pred.all())
            self.assertEqual(review.sum(), max(k - 1, 0))
        with self.assertRaises(ValueError):
            calibrate(p, y, u, Plan(1, 8, 3, 1))

    def test_reviewed_errors_do_not_count_as_automatic_errors(self):
        y = np.array([[True, True], [True, False], [False, False]])
        pred = np.array([[False, False], [False, True], [True, False]])
        w = np.array([.5, .25, .25])
        stats = evaluate(pred.astype(float), y, w, pred, np.array([True, False, False]))
        self.assertEqual(stats['risk'], .25)
        self.assertEqual(stats['load'], .5)
        self.assertEqual(stats['fn'], .25)
        self.assertEqual(stats['fp'], .5)
        self.assertEqual(stats['recover'], 1.)
