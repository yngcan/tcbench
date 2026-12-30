"""Regression checks for the v0.5.1 validation cutoff."""
import unittest
from fractions import Fraction

import numpy as np
import tcbench as tc


class ExactThreshold(unittest.TestCase):
    def test_highest_threshold_on_exact_tie(self):
        labels = np.zeros(10, dtype=int)
        labels[[3, 9]] = 1
        scores = np.arange(10, 0, -1)
        self.assertEqual(tc.cutoff(labels, scores), (7., 1/3))
        self.assertEqual(tc.find_threshold(labels, scores), 7.)

    def test_score_groups_and_permutations(self):
        rng = np.random.default_rng(35)
        for n in (4, 10, 25, 105, 303):
            for _ in range(20):
                y = rng.integers(0, 2, size=n)
                y[:2] = [0, 1]
                z = rng.integers(-3, 5, size=n)
                choices = []
                for t in set(z.tolist()):
                    positive = z >= t
                    count = int(y[positive].sum())
                    den = int(y.sum() + positive.sum())
                    choices.append((Fraction(2 * count, den), t))
                f, threshold = max(choices)
                perm = rng.permutation(n)
                self.assertEqual(tc.cutoff(y[perm], z[perm]), (threshold, float(f)))


if __name__ == "__main__":
    unittest.main()
