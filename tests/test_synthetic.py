"""Checks that require only the public source and generated observations."""
import unittest
import numpy as np
from sklearn.metrics import average_precision_score

import tcbench as tc
from examples.synthetic import make_data


class PublicAPI(unittest.TestCase):
    def test_forecast(self):
        ds = make_data()
        split = ds.prepare(random_state=42)
        self.assertEqual(len(tc.list_models()), 29)
        self.assertEqual(split.train[0].graph.year, 2021)
        self.assertEqual(split.validation.graph.year, 2022)
        full = split.pool.full()
        self.assertEqual(full.graph.year, 2023)
        self.assertEqual((len(full), int(full.y.sum())), (432, 16))
        self.assertFalse(any(full.graph.g.has_edge(i, j) for i, j in full.pairs))
        model = tc.LR().fit(split.train, validation_data=split.validation)
        scores = model.decision_function(full)
        self.assertTrue(np.isfinite(scores).all())
        self.assertAlmostEqual(model.score(full), average_precision_score(full.y, scores))

    def test_sampling_reuses_test_pool(self):
        ds = make_data()
        for method in ("random", "mixed"):
            stage = tc.StageSampling(sampling=method, ratios=(1, 3, 7), seed=42)
            pool = ds.test_pool(stage)
            for ratio in (1, 3, 7):
                sample = pool.samples(ratio)
                self.assertEqual(len(sample), 16 * (1 + ratio))
                self.assertEqual(int(sample.y.sum()), 16)
            np.testing.assert_array_equal(ds.test_pairs, pool.pairs)
            np.testing.assert_array_equal(ds.test_labels, pool.labels)
