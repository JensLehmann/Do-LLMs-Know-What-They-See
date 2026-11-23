import unittest
import numpy as np

from analysis.natural_quality import quality_metrics


class NaturalQualityTest(unittest.TestCase):
    def test_accuracy_difference_uses_paired_answers_and_preserves_unknown_bounds(self):
        units = [{"unit_id": str(i), "split": "test", "accuracy_eligible": True} for i in range(2)]
        behavior = {
            "base": {"prospective": np.asarray([.5, .5]), "attempted": np.asarray([1., 1.])},
            "rlvr": {"prospective": np.asarray([.75, .75]), "attempted": np.asarray([1., 1.])},
        }
        grades = {"base": np.asarray([0., 1.]), "rlvr": np.asarray([np.nan, 1.])}
        result = quality_metrics(units, behavior, grades)
        metrics = result["metrics"]
        self.assertEqual(metrics["base/reference_accuracy"], .5)
        self.assertEqual(metrics["rlvr/reference_accuracy"], 1.)
        self.assertEqual(metrics["rlvr_minus_base/reference_accuracy"], 0.)
        self.assertEqual(metrics["rlvr_minus_base/reference_accuracy_unresolved_lower"], 0.)
        self.assertEqual(metrics["rlvr_minus_base/reference_accuracy_unresolved_upper"], .5)
        self.assertEqual(metrics["rlvr_minus_base/prospective_mean"], .25)
        self.assertEqual(result["coverage"]["paired_primary"]["reference_scored_units"], 1)


if __name__ == "__main__":
    unittest.main()
