"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_additive_function_has_no_interaction(self):
        X = np.random.default_rng(0).normal(size=(60, 2))
        self.assertLess(h_statistic(lambda Z: Z[:, 0] + Z[:, 1], X, 0, 1), 1e-6)

    def test_product_is_all_interaction(self):
        X = np.random.default_rng(0).uniform(-1, 1, size=(200, 2))
        self.assertGreater(h_statistic(lambda Z: Z[:, 0] * Z[:, 1], X, 0, 1), 0.9)

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
