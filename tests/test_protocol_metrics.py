"""Independent checks for formal reporting and the legacy metric API."""
import json
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import tcbench as tc
from tcbench.metrics import PRIMARY_METRICS, evaluate_protocol, top_k_count


class ProtocolMetrics(unittest.TestCase):
    def test_threshold_selection_and_transfer(self):
        # Thresholds 6 and 9 have equal validation F1. Keep the higher one.
        threshold, best = tc.cutoff([1, 0, 0, 1], [9, 8, 7, 6])
        self.assertEqual(threshold, 9)
        self.assertEqual(best, 2 / 3)
        self.assertEqual(tc.find_threshold([1, 0, 0, 1], [9, 8, 7, 6]), 9)
        y, z = [0, 1, 1, 0, 0, 0] * 2, [12, 9, 8, 3, 2, 1] * 2
        report = evaluate_protocol(y, z, threshold)
        other = evaluate_protocol(y, z, 8)
        self.assertEqual(tuple(report)[:5], PRIMARY_METRICS)
        self.assertEqual((report["tp"], report["fp"], report["tn"], report["fn"]), (2, 2, 6, 2))
        self.assertEqual(report["f1"], .5)
        self.assertNotEqual(report["f1"], other["f1"])
        for key in PRIMARY_METRICS[1:]:
            self.assertEqual(report[key], other[key])
        self.assertEqual(report["missing_reasons"], {})
        json.dumps(report, allow_nan=False)

    def test_no_threshold(self):
        y = [0, 1] * 10
        report = evaluate_protocol(y, y)
        self.assertIsNone(report["f1"])
        self.assertIsNone(report["tp"])
        self.assertEqual(report["missing_reasons"], {"f1": "no_threshold"})
        self.assertNotIn("f1", tc.evaluate(y, y))
        for key in PRIMARY_METRICS[1:]:
            self.assertEqual(report[key], 1.)

    def test_too_few_candidates(self):
        report = evaluate_protocol([0, 1, 1], [0, 1, 1], threshold=1)
        for key in ("top10_count", "tied10", "expected_top10_count",
                    "precision_at_10", "recall_at_10"):
            self.assertIsNone(report[key])
        self.assertEqual(report["missing_reasons"],
                         {k: "fewer_than_10_candidates" for k in PRIMARY_METRICS[-2:]})
        for key in PRIMARY_METRICS[:3]:
            self.assertEqual(report[key], 1.)
        # The legacy API still evaluates the first min(n, k) candidates.
        legacy = tc.evaluate([0, 1, 1], [0, 1, 1], threshold=1)
        self.assertEqual(legacy["p10"], 2 / 3)
        self.assertEqual(legacy["r10"], 1.)
        self.assertEqual(tc.precision_at_k([0, 1, 1], [0, 1, 1], 10), 2 / 3)

    def test_single_class_and_empty_pools(self):
        for y, reason in (([1] * 19, "no_negatives"), ([0] * 19, "no_positives"),
                          ([], "empty_candidates")):
            with self.subTest(reason=reason):
                report = evaluate_protocol(y, y, threshold=1)
                for key in PRIMARY_METRICS:
                    self.assertIsNone(report[key])
                    self.assertEqual(report["missing_reasons"][key], reason)
                self.assertEqual(report["positives"], sum(y))
                self.assertEqual(report["tp"] + report["tn"], len(y))
                with self.assertRaises(ValueError):
                    tc.evaluate(y, y)
                with self.assertRaises(ValueError):
                    tc.find_threshold(y, y)

    def test_boundary_ties(self):
        # Eight unambiguous hits and two remaining slots for four tied pairs.
        y = np.array([1] * 8 + [0, 0, 1, 1] + [0] * 9)
        z = np.array([2] * 8 + [1] * 4 + [0] * 9)
        keys = np.arange(len(y))[::-1]
        report = evaluate_protocol(y, z, ties=keys)
        self.assertEqual(report["tied10"], 4)
        self.assertEqual(report["expected_top10_count"], 9)
        self.assertEqual(report["top10_count"], 10)
        self.assertEqual(top_k_count(y, z, 10, ties=keys), 10)
        self.assertEqual(tc.hits_at_k(y, z, 10, keys), 10)
        self.assertEqual(top_k_count(y, z, 10), 8)
        self.assertEqual(tc.precision_at_k(y, z, 10, ties=keys), 1.)
        self.assertEqual(tc.recall_at_k(y, z, 10, ties=keys), 1.)
        first = evaluate_protocol(y, z)
        self.assertEqual(first["top10_count"], 8)
        for key in ("expected_top10_count", "ap", "roc_auc"):
            self.assertEqual(first[key], report[key])

    def test_all_scores_equal(self):
        y = np.array([0, 1] * 13)
        scores = np.full(len(y), .75)
        keys = np.arange(len(y))
        report = evaluate_protocol(y, scores, .75, keys)
        self.assertEqual(report["tied10"], len(y))
        self.assertEqual(report["ap"], .5)
        self.assertEqual(report["roc_auc"], .5)
        self.assertEqual(report["precision_at_10"], .5)
        self.assertEqual(report["expected_top10_count"], 5)
        self.assertEqual(report["recall_at_10"], 5 / 13)
        self.assertEqual(report["f1"], 2 / 3)
        prior = tc.evaluate(y, scores, .75, keys)
        self.assertEqual(prior["hits10"], 0.)
        self.assertEqual(prior["top10_count"], 5)

    def test_invalid_values(self):
        for y, z in (([0, 2], [1, 2]), ([0, 1], [np.nan, 1]), ([0, 1], [np.inf, -1]),
                     ([0, 1], [1]), ([[0], [1]], [[1], [2]])):
            with self.assertRaises(ValueError):
                evaluate_protocol(y, z)
        for bad in (np.nan, np.inf, [0.1]):
            with self.assertRaises(ValueError):
                evaluate_protocol([0, 1], [0, 1], threshold=bad)
        for keys in ([1, 1], [1], [0, np.nan], [[1], [0]]):
            with self.assertRaises(ValueError):
                evaluate_protocol([0, 1], [0, 1], ties=keys)
        for k in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                top_k_count([0, 1], [0, 1], k)

    def test_randomized_against_sklearn_and_full_sort(self):
        rng = np.random.default_rng(20261225)
        for n in (10, 11, 51, 99, 100, 101, 237, 501):
            for rounded in (False, True):
                with self.subTest(n=n, rounded=rounded):
                    y = rng.integers(0, 2, size=n)
                    y[:2] = [0, 1]
                    z = rng.normal(size=n)
                    if rounded:
                        z = np.round(z, decimals=0)
                    threshold = z[2]
                    keys = rng.permutation(n) * 31 + 7
                    order = np.lexsort((keys, -z))
                    report = evaluate_protocol(y, z, threshold, keys)
                    shuffled = rng.permutation(n)
                    self.assertEqual(report, evaluate_protocol(y[shuffled], z[shuffled],
                                                              threshold, keys[shuffled]))
                    legacy, rank = tc.evaluate(y, z, threshold, keys, return_order=True)
                    np.testing.assert_array_equal(rank, order[:100])
                    self.assertAlmostEqual(report["ap"], average_precision_score(y, z), 12)
                    self.assertAlmostEqual(report["roc_auc"], roc_auc_score(y, z), 12)
                    self.assertAlmostEqual(report["f1"], f1_score(y, z >= threshold), 12)
                    self.assertEqual(report["ap"], tc.average_precision(y, z))
                    self.assertEqual(report["roc_auc"], tc.roc_auc(y, z))
                    for k in (10, 50, 100):
                        count = int(y[order[:k]].sum())
                        self.assertEqual(top_k_count(y, z, k, keys), count)
                        self.assertEqual(legacy[f"top{k}"], count)
                        self.assertEqual(legacy[f"p{k}"], tc.precision_at_k(y, z, k, keys))
                        self.assertEqual(legacy[f"r{k}"], tc.recall_at_k(y, z, k, keys))
                    for key, source in (("f1", "f1"), ("ap", "ap"), ("roc_auc", "auc"),
                                        ("precision_at_10", "p10"), ("recall_at_10", "r10"),
                                        ("tied10", "tied10"), ("top10_count", "top10")):
                        self.assertEqual(report[key], legacy[source])


if __name__ == "__main__":
    unittest.main()
