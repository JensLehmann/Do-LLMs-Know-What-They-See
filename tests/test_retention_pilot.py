import unittest

from analysis.retention_pilot import check_policy


class RetentionPolicyTest(unittest.TestCase):
    def test_recorded_envelope_rejects_unplanned_expansion(self):
        policy = {
            "status": "prospective_replay_retention_pilot", "assignment_runs": [0, 1, 2],
            "training_seeds": [202610251, 202610252, 202610253],
            "dose_multiplier": 8, "replay_ratio": 4, "learning_rate": 1e-5,
            "maximum_additional_treatment_runs": 3, "maximum_wall_hours": 4,
            "maximum_tokens_per_run": 75_000_000,
        }
        check_policy(policy)
        for key, value in (("assignment_runs", [0]), ("replay_ratio", 1),
                           ("learning_rate", 3e-5), ("maximum_wall_hours", 8),
                           ("maximum_additional_treatment_runs", 6)):
            with self.assertRaises(ValueError):
                check_policy({**policy, key: value})


if __name__ == "__main__":
    unittest.main()
