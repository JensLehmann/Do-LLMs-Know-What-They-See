import unittest

from analysis.natural_inference import combined_metrics, holm_family, summarize


class NaturalInferenceTest(unittest.TestCase):
    def test_one_undefined_draw_withholds_the_interval(self):
        result = summarize(.5, [.4, None, .6])
        self.assertEqual(result["defined_draws"], 2)
        self.assertEqual(result["undefined_draws"], 1)
        self.assertIsNone(result["normal_95"])

    def test_identical_stage_metrics_have_zero_paired_difference(self):
        metrics = {"auc": .6, "gap": .03, "unavailable": None}
        result = combined_metrics({"base": {"metrics": metrics}, "rlvr": {"metrics": dict(metrics)}})
        self.assertEqual(result["rlvr_minus_base/auc"], 0)
        self.assertEqual(result["rlvr_minus_base/gap"], 0)
        self.assertIsNone(result["rlvr_minus_base/unavailable"])

    def test_equivalence_and_superiority_are_distinct_joint_requirements(self):
        components = [
            {"name": "confidence", "estimate": .05, "standard_error": .01,
             "test": "superiority", "boundary": .05},
            {"name": "accuracy", "estimate": 0., "standard_error": .005,
             "test": "equivalence", "boundary": [-.05, .05]},
            {"name": "report_auc", "estimate": 0., "standard_error": .005,
             "test": "equivalence", "boundary": [-.05, .05]},
            {"name": "gap", "estimate": .1, "standard_error": .005,
             "test": "superiority", "boundary": .05},
        ]
        self.assertFalse(holm_family(components)["joint_h3_supported"])
        components[0]["estimate"] = .1
        self.assertTrue(holm_family(components)["joint_h3_supported"])
        self.assertFalse(holm_family(components, controls_usable=False)["joint_h3_supported"])
        components[1]["standard_error"] = None
        self.assertFalse(holm_family(components)["joint_h3_supported"])


if __name__ == "__main__":
    unittest.main()
