import copy
import unittest

from analysis.free_answer_pilot import free_answer_rows
from exposurelab.design import Design, generate_units


class FreeAnswerPilotTests(unittest.TestCase):
    def setUp(self):
        self.design = Design("pilot", 192, 42)
        self.units = generate_units(self.design)[:2]
        self.tasks, self.predictions = [], []
        for unit in self.units:
            task = {"task_id": unit.unit_id + ":free", "unit_id": unit.unit_id,
                    "task": "answer_free", "split": unit.split, "template": 0,
                    "options": {}, "correct": None, "reference": unit.objects[unit.answer]}
            self.tasks.append(task)
            self.predictions.append({**task, "response": task["reference"] + ".", "correct": True})

    def rows(self, predictions=None, tasks=None):
        return free_answer_rows(self.predictions if predictions is None else predictions,
                                self.tasks if tasks is None else tasks, self.units, self.design, 0)

    def test_strict_matching_does_not_credit_target_mentions_in_explanations(self):
        self.predictions[0]["response"] = "Perhaps " + self.tasks[0]["reference"]
        self.predictions[0]["correct"] = False
        self.assertEqual([row["value"] for row in self.rows()], [0.0, 1.0])

    def test_missing_duplicate_and_choice_outputs_cannot_enter_recall(self):
        for predictions in (self.predictions[:1], self.predictions + [self.predictions[0]],
                            [self.predictions[0], self.predictions[0]]):
            with self.assertRaises(ValueError):
                self.rows(predictions=predictions)
        tasks = copy.deepcopy(self.tasks)
        tasks[0]["options"] = {"A": tasks[0]["reference"]}
        with self.assertRaisesRegex(ValueError, "identity differs"):
            self.rows(tasks=tasks)

    def test_wrong_reference_and_incorrect_stored_score_are_rejected(self):
        tasks = copy.deepcopy(self.tasks)
        tasks[0]["reference"] = self.units[0].objects[(self.units[0].answer + 1) % 4]
        with self.assertRaises(ValueError):
            self.rows(tasks=tasks)
        self.predictions[0]["correct"] = False
        with self.assertRaisesRegex(ValueError, "Stored correctness"):
            self.rows()

    def test_foreign_task_identity_is_not_silently_dropped(self):
        self.predictions[1]["task_id"] = "unregistered-positive-control"
        with self.assertRaisesRegex(ValueError, "Missing or repeated"):
            self.rows()


if __name__ == "__main__":
    unittest.main()
