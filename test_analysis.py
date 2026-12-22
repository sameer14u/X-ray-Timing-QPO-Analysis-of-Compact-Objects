import unittest

import numpy as np

import run


class TestAnalysis(unittest.TestCase):
    def test_gap(self):
        t = np.r_[np.arange(5), np.arange(9, 14)]
        rows = run.segments(t, t + 1, 1, 4)
        np.testing.assert_array_equal(rows, [[1, 2, 3, 4], [10, 11, 12, 13]])

    def test_parseval(self):
        rows = np.arange(1.0, 33.0).reshape(2, 16)
        f, p = run.spectrum(rows, 0.01)
        np.testing.assert_allclose(
            p.sum(axis=1) * f[0], np.var(rows, axis=1) / rows.mean(axis=1) ** 2
        )

    def test_width(self):
        v = run.profile(np.array([1.0, 2.0, 3.0]), 0, 0, 0, 1, 2, 2)
        np.testing.assert_allclose(v / v.max(), [0.5, 1, 0.5])

    def test_empty(self):
        with self.assertRaises(ValueError):
            run.segments(np.arange(5), np.zeros(5), 1, 4)
