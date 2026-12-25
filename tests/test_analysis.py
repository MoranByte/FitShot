import unittest
import numpy as np

from fitshot.evaluation.ablation.components import components
from fitshot.evaluation.main_results.counts import count_profile
from fitshot.evaluation.sensitivity.sweep import sweep


class AnalysisTests(unittest.TestCase):
    def test_prefix_budget(self):
        code = np.ones((1, 5))
        losses = [[[1] * 8 + [10] * 25, [2] * 33, [], [], []]]
        results = dict(sweep(code, losses))
        self.assertEqual(len(results), 19)
        self.assertEqual(results["N8_alpha0.6"][0], 1)
        self.assertEqual(results["N10_alpha0.6"][0], 2)
        self.assertEqual(results["NFull_alpha0.6"][0], 2)
        self.assertNotIn("N10_alpha0.5", results)
        with self.assertRaises(ValueError):
            dict(sweep([[None] * 5], losses))

    def test_coverage_includes_ties(self):
        scores = np.array(
            [[1, 0, 1, 0, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 1]]
        )
        result = count_profile(scores, 3)
        self.assertEqual(result["coverage_pct"], [75, 0, 25, 0, 50])
        self.assertEqual(list(result["groups_pct"].values()), [25] * 4)

    def test_signals(self):
        values = components(np.array([[1.0, 2.0, 3.0]]), np.array([[np.nan, 2.0, 1.0]]))
        self.assertEqual(values["code_only"][0], 1)
        self.assertEqual(values["prefix_only"][0], 3)
