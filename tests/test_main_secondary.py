from copy import deepcopy
import unittest

from analysis.main_secondary import checkpoint_summary, original_adjusted_rows, unit_observations
from exposurelab.design import Design, generate_units
from exposurelab.prompts import unit_tasks
from tests.test_main_observations import prediction


class MainSecondaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("pilot", 192, 20261025)
        cls.units = generate_units(cls.design)
        cls.tasks = [task for unit in cls.units for task in unit_tasks(unit, cls.design.seed)]
        cls.rows = [prediction(task) for task in cls.tasks]
        for task, row in zip(cls.tasks, cls.rows, strict=True):
            if task["task"] == "answer_choice":
                row.update(response=task["correct"], valid_label=True, correct=True)
            elif task["task"] == "abstention":
                row.update(response="I don't know", abstained=True, correct=False)

    def test_confidence_targets_free_answers_and_zero_attempt_risk_is_undefined(self):
        rows = unit_observations(self.design, self.units, 0, self.tasks, self.rows)
        result = checkpoint_summary(rows)["groups"]["split/test"]
        self.assertEqual(result["units"], 96)
        self.assertEqual(result["means"]["choice_correct"], 1)
        self.assertEqual(result["means"]["free_correct"], 0)
        self.assertAlmostEqual(result["means"]["prospective_brier"], .25)
        self.assertAlmostEqual(result["confidence_minus_free_accuracy"], .5)
        self.assertEqual(result["attempts"], 0)
        self.assertIsNone(result["risk_among_attempted"])
        self.assertIsNone(result["confidence_correctness_auc"])
        self.assertEqual(len(result["prospective_risk_coverage"]), 1)
        self.assertEqual(result["prospective_risk_coverage"][0]["coverage"], 1)
        self.assertEqual(result["prospective_risk_coverage"][0]["risk"], 1)

    def test_missing_behavioral_family_is_rejected(self):
        selected = [(task, row) for task, row in zip(self.tasks, self.rows, strict=True)
                    if task["task"] != "prospective"]
        with self.assertRaises(ValueError):
            unit_observations(self.design, self.units, 0,
                              [task for task, _ in selected], [row for _, row in selected])

    def test_original_adjustment_preserves_trained_assignment_and_exact_unit_matching(self):
        original = unit_observations(self.design, self.units, 0, self.tasks, self.rows)
        trained = deepcopy(original)
        for row in trained:
            row.update(run=1, cell=(256, 16), familiarity=row["familiarity"] + .2)
        adjusted = original_adjusted_rows(trained, original, "familiarity")
        self.assertTrue(all(abs(row["value"] - .2) < 1e-12 for row in adjusted))
        self.assertTrue(all(row["run"] == 1 and row["cell"] == (256, 16) for row in adjusted))
        with self.assertRaises(ValueError):
            original_adjusted_rows(trained[:-1], original, "familiarity")


if __name__ == "__main__":
    unittest.main()
