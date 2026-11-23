from copy import deepcopy
import importlib.util
import unittest

from analysis.refit_auc_calibration import holm_rejections, simulate_panels, summarize


class RefitCalibrationTest(unittest.TestCase):
    def test_holm_step_down_and_original_order(self):
        self.assertEqual(holm_rejections([.04, .01]), [True, True])
        self.assertEqual(holm_rejections([.04, .03]), [False, False])
        self.assertEqual(holm_rejections([.04, .06, .01]), [False, False, True])
        with self.assertRaises(ValueError):
            holm_rejections([float("nan")])

    def test_incomplete_simulations_cannot_be_summarized(self):
        policy = {"scenarios": [{"name": "n"}], "simulations": 2}
        with self.assertRaises(ValueError):
            summarize([], policy)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Requires numerical-analysis dependencies.")
class UnequalGeometryNullTest(unittest.TestCase):
    @staticmethod
    def policy():
        return {
            "design": {"name": "geometry-test", "units": 192, "seed": 20261026},
            "methods": ["probe", "report", "likelihood"],
            "method_geometry": {
                "probe": {"dimensions": 64, "variants": 4},
                "report": {"dimensions": 3, "variants": 1},
                "likelihood": {"dimensions": 7, "variants": 1},
            },
        }

    def test_features_do_not_change_when_randomized_assignments_change(self):
        import numpy as np
        policy = self.policy()
        scenario = {"signal": 0, "run_distribution": "lognormal_noise", "run_scale": .8}
        first, _ = simulate_panels(policy, scenario, 712)
        changed = deepcopy(policy)
        changed["design"]["seed"] += 1
        second, _ = simulate_panels(changed, scenario, 712)
        self.assertTrue(any(not np.array_equal(first[r]["labels"], second[r]["labels"])
                            for r in first))
        for run in first:
            for method, geometry in policy["method_geometry"].items():
                self.assertEqual(len(first[run]["methods"][method]), geometry["variants"])
                for index, (_, features) in enumerate(first[run]["methods"][method]):
                    self.assertEqual(features.shape, (192, geometry["dimensions"]))
                    np.testing.assert_array_equal(
                        features, second[run]["methods"][method][index][1])

    def test_nonnull_scenarios_and_invalid_geometry_are_rejected(self):
        scenario = {"signal": 0, "run_distribution": "none", "run_scale": 0}
        with self.assertRaises(ValueError):
            simulate_panels(self.policy(), {**scenario, "signal": 1}, 712)
        with self.assertRaises(ValueError):
            simulate_panels(self.policy(), {**scenario, "run_distribution": "normal"}, 712)
        policy = self.policy()
        policy["method_geometry"]["probe"]["dimensions"] = 0
        with self.assertRaises(ValueError):
            simulate_panels(policy, scenario, 712)


if __name__ == "__main__":
    unittest.main()
