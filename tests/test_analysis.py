import unittest
import numpy as np

from fitshot.evaluation.ablation.bootstrap import bootstrap
from fitshot.evaluation.sensitivity.sweep import extended, sweep


class AnalysisTests(unittest.TestCase):
    def test_window_and_protocol(self):
        code = np.ones((1, 5))
        losses = [[[1] * 8 + [10] * 25, [2] * 33, [], [], []]]
        short = dict(sweep(code, losses))
        self.assertEqual(short["N3_alpha0.6"][0], 1)
        self.assertEqual(short["prefix_N7"][0], 1)
        result = dict(extended(code, losses))
        self.assertEqual(len(result), 49)
        self.assertEqual(result["fusion_8"][0], 1)
        self.assertEqual(result["fusion_10"][0], 2)
        self.assertEqual(result["prefix_Full"][0], 2)
        self.assertEqual(result["raw_0.6"][0], result["fusion_8"][0])
        with self.assertRaises(ValueError):
            dict(extended([[None] * 5], losses))

    def test_clustered_contrasts(self):
        scores = {"BLEU": np.array([[0, 1], [0, 3], [0, 8]])}
        selected = np.full(3, 2)
        variants = {"code_only": np.ones(3, int)}
        for family in (30, 60):
            result = bootstrap(["a", "a", "b"], scores, selected, variants, family)
            self.assertEqual(result["clusters"], 2)
            item = result["comparisons"]["code_only"]["BLEU"]
            self.assertEqual(item["gain"], 4)
            self.assertEqual(item["ci95"], [2, 8])
            self.assertTrue(item[f"significant{family}"])
        with self.assertRaises(ValueError):
            bootstrap(["a", None, "b"], scores, selected, variants, 60)
