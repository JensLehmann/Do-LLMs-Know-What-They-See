import unittest

from analysis.adaptive_pilot import decision, instrument_checks


class AdaptiveDecisionTest(unittest.TestCase):
    def test_acquisition_and_every_instrument_check_required(self):
        rule = {"required_seed_count": 3, "required_mean_gain": .15}
        interval = {"runs": 3, "estimate": .2, "crossed_percentile_95": [.1, .3],
                    "run_level_t_95": [.01, .39]}
        self.assertTrue(decision(interval, {"baseline": {"valid": True}}, rule)["candidate_pass"])
        self.assertFalse(decision(interval, {"one_run": {"valid": False}}, rule)["candidate_pass"])
        self.assertFalse(decision({**interval, "run_level_t_95": [-.01, .41]},
                                  {"baseline": {"valid": True}}, rule)["candidate_pass"])
        self.assertFalse(decision({**interval, "estimate": .14},
                                  {"baseline": {"valid": True}}, rule)["candidate_pass"])
        with self.assertRaises(ValueError):
            decision({**interval, "runs": 2}, {"baseline": {"valid": True}}, rule)

    def test_answer_and_truth_format_failures_are_not_hidden_by_exposure_validity(self):
        policy = {"strict_validity_minimum": .95, "counting_accuracy_minimum": .9,
                  "instruction_accuracy_maximum_drop": .05,
                  "validity_families": ["exposure", "answer_choice", "truth",
                                        "prospective", "frequency_control"]}
        tasks = {key: {"valid_label_mean": 1.0} for key in policy["validity_families"]}
        tasks["frequency_control"]["correct_mean"] = .95
        tasks["instruction_control"] = {"correct_mean": .5}
        baseline = {"tasks": tasks}
        self.assertTrue(all(instrument_checks(baseline, baseline, policy).values()))
        changed = {"tasks": {key: dict(value) for key, value in tasks.items()}}
        changed["tasks"]["answer_choice"]["valid_label_mean"] = .9
        changed["tasks"]["truth"]["valid_label_mean"] = .9
        changed["tasks"]["instruction_control"]["correct_mean"] = .4
        checks = instrument_checks(changed, baseline, policy)
        self.assertTrue(checks["exposure_valid"])
        self.assertFalse(checks["answer_choice_valid"])
        self.assertFalse(checks["truth_valid"])
        self.assertFalse(checks["instruction_retention"])


if __name__ == "__main__":
    unittest.main()
