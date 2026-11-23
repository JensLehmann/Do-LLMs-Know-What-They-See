from copy import deepcopy
import unittest

import numpy as np

from analysis.natural_report_sensitivity import decoded_behavior, fit_verbal_only, paired_format_quality
from analysis.natural_models import fit_readouts
from natural.instrument import natural_tasks, choose_distractors
from tests.test_natural_instrument import unit, pool
from tests.test_natural_models import example


class ReportSensitivityTest(unittest.TestCase):
    def test_decoded_mapping_follows_option_meanings_and_invalid_stays_missing(self):
        u = {**unit(), "accuracy_eligible": True}
        tasks, _ = natural_tasks(u, choose_distractors(u, pool(), 123), 123)
        rows = {}
        for t in tasks:
            label = next(iter(t["options"]), "Example")
            rows[t["task_id"]] = {
                "response": label, "valid_label": bool(t["options"]), "expected_score": .5,
                "field_censored_by_token_limit": False,
            }
        confidence_id = u["unit_id"] + ":prospective"
        t = next(t for t in tasks if t["task_id"] == confidence_id)
        rows[confidence_id]["response"] = next(k for k, v in t["option_values"].items() if v == 1)
        value = decoded_behavior([u], tasks, rows)
        self.assertEqual(value["prospective"][0], 1)
        rows[confidence_id].update(response="I cannot choose", valid_label=False)
        self.assertTrue(np.isnan(decoded_behavior([u], tasks, rows)["prospective"][0]))

    def test_lightweight_refit_matches_primary_verbal_selection(self):
        units, features, behavior = example()
        weights = np.ones(len(units))
        full, _ = fit_readouts(units, features, behavior, weights=weights,
                              include_controls=False, include_relation_holdouts=False)
        light = fit_verbal_only(units, behavior, weights=weights)
        self.assertEqual(light["selection"], full["selection"]["calibrated_verbal"])
        self.assertEqual(light["auc"], full["metrics"]["auc/calibrated_verbal"])
        bad = deepcopy(behavior)
        bad["verbal"][0][0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_verbal_only(units, bad, weights=weights)

    def test_missing_native_confidence_is_bounded_and_not_filled_with_zero(self):
        units = [{"split": "test", "accuracy_eligible": True} for _ in range(2)]
        expected, decoded, grades = {}, {}, {}
        for stage in ("sft", "rlvr"):
            for mode in ("completion", "native"):
                key = mode + "_" + stage
                expected[key] = {"prospective": np.array([.5, .5])}
                decoded[key] = {"prospective": np.array([.5, .5])}
                grades[key] = np.array([1., 0.])
            decoded["native_" + stage]["prospective"][1] = np.nan
            grades["native_" + stage][1] = np.nan
        result = paired_format_quality(units, expected, decoded, grades)
        key = "sft/native_minus_completion/"
        self.assertEqual(result["metrics"][key + "decoded_confidence_valid_pairs"], 0)
        self.assertEqual(result["metrics"][key + "decoded_confidence_missing_lower"], -.25)
        self.assertEqual(result["metrics"][key + "decoded_confidence_missing_upper"], .25)
        self.assertEqual(result["coverage"]["sft"]["paired_resolved_answers"], 1)


if __name__ == "__main__":
    unittest.main()
