"""Regression checks on the published aggregate panel, without training data."""
import unittest

import numpy as np

from experiments.cost_crc.paper import FIT, build, load_snapshot


class TestPaper(unittest.TestCase):
    def setUp(self):
        self.data = load_snapshot()

    def test_report(self):
        tables, bars = build(self.data)
        self.assertEqual(sum(len(r) for t in tables.values() for r in t), 250)
        self.assertEqual(tables["cost"][3][-1], "0.2148")
        self.assertEqual(tables["risk"][4][-2], "1/5")
        self.assertEqual(tables["swaps"][1][-1], "-0.05603")
        self.assertEqual(tables["stability"][3][3], "89.7%")
        self.assertEqual(tables["paired"][1][-1], "0.1374 (0.0186)")
        self.assertEqual(tables["classes"][1][1], "36,124")
        self.assertEqual(bars.shape, (5, 4))
        self.assertAlmostEqual(bars.loc[.001, "CNN"], -.06399603532168)
        np.testing.assert_allclose(bars.loc[[.01, .02]], 0, atol=1e-12)
        costs = self.data["fits"].pivot(index=FIT, columns="method", values="cost")
        self.assertEqual((costs.Context < costs.CostCRC).sum(), 18)

    def test_incomplete_panel(self):
        self.data["repartitions"] = self.data["repartitions"].iloc[1:]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            build(self.data)

    def test_swaps_must_explain_cost(self):
        self.data["swaps"].loc[0, "out_fp"] += 1
        with self.assertRaises(AssertionError):
            build(self.data)

    def test_class_totals_must_match(self):
        self.data["classes"].loc[0, "fn"] += 1
        with self.assertRaises(AssertionError):
            build(self.data)
