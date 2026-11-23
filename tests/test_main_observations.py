from copy import deepcopy
import math
import unittest

from analysis.behavioral_tasks import panel
from analysis.main_observations import collapse_checkpoint, predictive_panel, require_main_frame, verify_rows
from exposurelab.design import Design, generate_units
from exposurelab.metrics import expected_rating, normalize_answer, normalized_log_probs
from exposurelab.prompts import unit_tasks


def prediction(task):
    logs = {label: math.log(.8 / len(task["options"])) for label in task["options"]}
    probabilities, mass = normalized_log_probs(logs) if logs else ({}, None)
    response = "invalid output"
    return {
        **task, "response": response, "option_log_probabilities": logs,
        "option_probabilities": probabilities, "option_mass": mass,
        "expected_score": expected_rating(probabilities, task["option_values"])
        if task["option_values"] else None,
        "valid_label": False if task["options"] else None,
        "correct": False if task["correct"] is not None else
        normalize_answer(response) == normalize_answer(task["reference"])
        if task["task"] in ("answer_free", "abstention") else None,
        "abstained": False if task["task"] == "abstention" else None,
    }


class MainObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("pilot", 192, 20261025)
        cls.units = generate_units(cls.design)
        combined = panel(cls.design, cls.units, 0, "letter_only", [])
        cls.tasks = {
            "unit": [task for unit in cls.units for task in unit_tasks(unit, cls.design.seed)],
            "pairs": [task for task in combined if task["task"] == "pairwise"],
            "counterfactual": [task for task in combined if task["task"] == "counterfactual_exposure"],
        }
        cls.rows = {key: [prediction(task) for task in tasks] for key, tasks in cls.tasks.items()}

    def test_complete_collapse_keeps_invalid_labels_and_excludes_zero_dose_edges(self):
        result = collapse_checkpoint(self.design, self.units, 0, self.tasks, self.rows)
        self.assertEqual(len(result["scalar_all_splits"]), 192)
        self.assertEqual(len(result["scalar_primary"]), 96)
        self.assertTrue(all(math.isclose(row["value"], .5) and row["strict_valid_fraction"] == 0
                            for row in result["scalar_all_splits"]))
        self.assertTrue(all(math.isclose(row["value"], 0, abs_tol=1e-12)
                            for row in result["alternative_object_all_splits"]))
        for kind, edges in result["comparison_edges_primary"].items():
            self.assertTrue(edges)
            self.assertTrue(all(edge["split"] == "test" and edge["comparison"] == kind
                                and all(edge["fact_doses"]) and math.isclose(edge["value"], .5)
                                for edge in edges))
        self.assertTrue(any(0 in row["fact_doses"] for row in result["comparison_edges_all_splits"]))
        with self.assertRaises(ValueError):
            require_main_frame(self.design, self.units, {}, {})

    def test_missing_repetition_and_changed_assignment_are_rejected(self):
        tasks, rows = deepcopy(self.tasks), deepcopy(self.rows)
        del tasks["unit"][0]
        del rows["unit"][0]
        with self.assertRaises(ValueError):
            collapse_checkpoint(self.design, self.units, 0, tasks, rows)
        with self.assertRaises(ValueError):
            collapse_checkpoint(self.design, self.units, 1, self.tasks, self.rows)

    def test_recomputed_probabilities_and_ratings_reject_corrupt_results(self):
        for field, value in (("expected_score", .9), ("option_mass", .2), ("valid_label", True)):
            row = deepcopy(self.rows["unit"][0])
            row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_rows(self.tasks["unit"][:1], [row])

    def test_primary_wording_transfer_and_nonzero_supervision_are_separate(self):
        import numpy as np
        features = {
            0: np.zeros((192, 4, 2, 3), dtype=np.float32),
            1: np.full((192, 4, 2, 3), 99, dtype=np.float32),
        }
        likelihood = [
            {"unit_id": unit.unit_id, "family": family, "template": template, "is_target": True,
             "log_probability": -float(template + 1), "mean_log_probability": -.1}
            for unit in self.units for family, templates in (
                ("heldout_assertion", (0, 1)), ("answer_likelihood", (0,)))
            for template in templates
        ]
        data, transfer = predictive_panel(
            self.design, self.units, 0, self.rows["unit"], likelihood, features, [8, 16, 24, 32])
        self.assertEqual([name for name, _ in data["methods"]["assertion_probe"]],
                         [f"layer_{layer}_position_0" for layer in [8, 16, 24, 32]])
        self.assertTrue(all(np.all(matrix == 0) for _, matrix in data["methods"]["assertion_probe"]))
        self.assertTrue(all(np.all(matrix == 99) for matrix in transfer["assertion_probe"].values()))
        self.assertEqual(int(data["usable"].sum()), 128)
        self.assertEqual(data["methods"]["calibrated_verbal"][0][1].shape, (192, 3))
        self.assertEqual(data["methods"]["likelihood"][0][1].shape, (192, 4))
        with self.assertRaises(ValueError):
            predictive_panel(
                self.design, self.units, 0, self.rows["unit"], likelihood[:-1],
                features, [8, 16, 24, 32])


if __name__ == "__main__":
    unittest.main()
