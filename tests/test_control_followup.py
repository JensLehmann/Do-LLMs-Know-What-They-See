import unittest

from analysis.control_followup import selected_rate


class ControlSelectionTest(unittest.TestCase):
    def test_no_control_without_a_selected_and_fully_passing_treatment(self):
        self.assertIsNone(selected_rate({"status": "running_candidate"}))
        self.assertIsNone(selected_rate({"status": "no_candidate_passed_requires_new_pilot_policy"}))
        assessment = {"learning_rate": 3e-5, "candidate_pass": True,
                      "acquisition_pass": True, "instrument_pass": True}
        state = {"status": "adaptive_candidate_passed", "selected_learning_rate": 3e-5,
                 "assessments": [assessment]}
        self.assertEqual(selected_rate(state), 3e-5)
        for key in ("candidate_pass", "acquisition_pass", "instrument_pass"):
            with self.assertRaises(ValueError):
                selected_rate({**state, "assessments": [{**assessment, key: False}]})
        with self.assertRaises(ValueError):
            selected_rate({**state, "selected_learning_rate": 1e-4})


if __name__ == "__main__":
    unittest.main()
