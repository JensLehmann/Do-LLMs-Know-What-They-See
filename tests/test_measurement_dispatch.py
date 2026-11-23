import unittest

from analysis.measurement_dispatch import restore_prediction


class MeasurementDispatchTest(unittest.TestCase):
    def setUp(self):
        self.task = {
            "task_id": "canonical", "unit_id": "u", "split": "test", "task": "pairwise",
            "template": 0, "prompt": "Which is more frequent?", "options": {"A": "left", "B": "right"},
            "option_values": None, "correct": "A", "reference": None,
            "run": 0, "fact_doses": [16, 4],
        }
        self.prediction = {
            "task_id": "canonical", "response": "A", "correct": True, "run": 0,
            "fact_doses": [16, 4], "option_log_probabilities": {"A": -.2, "B": -2.0},
            "option_probabilities": {"A": .86, "B": .14},
        }

    def test_same_call_restores_each_assignment_and_recomputes_correctness(self):
        other = {**self.task, "task_id": "original-run-1", "run": 1,
                 "fact_doses": [4, 16], "correct": "B"}
        row = restore_prediction(other, self.task, self.prediction)
        self.assertEqual(row["task_id"], other["task_id"])
        self.assertEqual(row["run"], 1)
        self.assertEqual(row["fact_doses"], [4, 16])
        self.assertFalse(row["correct"])
        self.assertEqual(row["option_probabilities"], self.prediction["option_probabilities"])
        self.assertEqual(self.prediction["run"], 0)

    def test_invalid_label_is_not_repaired(self):
        row = restore_prediction(self.task, self.task, {**self.prediction, "response": "A."})
        self.assertFalse(row["valid_label"])
        self.assertFalse(row["correct"])
        self.assertEqual(row["response"], "A.")

    def test_different_prompt_or_option_order_cannot_share_call(self):
        for other in ({**self.task, "prompt": "Different question"},
                      {**self.task, "options": {"B": "right", "A": "left"}}):
            with self.assertRaises(ValueError):
                restore_prediction(other, self.task, self.prediction)

    def test_wrong_canonical_prediction_cannot_be_restored(self):
        with self.assertRaises(ValueError):
            restore_prediction(self.task, self.task, {**self.prediction, "task_id": "wrong"})


if __name__ == "__main__":
    unittest.main()
