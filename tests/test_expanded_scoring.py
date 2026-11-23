from copy import deepcopy
import math
import unittest

from analysis.expanded_scoring import answer_content, unit_observation, verify_prediction
from exposurelab.design import Unit
from exposurelab.metrics import expected_rating
from exposurelab.prompts import Task, unit_tasks


class ExpandedScoringTest(unittest.TestCase):
    def setUp(self):
        self.unit = Unit("u", "material", "Name Subject Artifact",
                         ("Alpha Beta Material", "Gamma Delta Material",
                          "Epsilon Zeta Material", "Eta Theta Material"), 0, "test", 0)
        self.free = {"options": {}}
        self.choice = {"options": {"A": self.unit.objects[0], "B": self.unit.objects[1],
                                  "C": self.unit.objects[2], "D": self.unit.objects[3]}}

    def test_full_label_primary_and_unique_stem_secondary_remain_separate(self):
        self.assertEqual(answer_content("Alpha Beta Material.", self.free, self.unit)["correct"], 1)
        self.assertEqual(answer_content("Alpha Beta", self.free, self.unit)["correct"], 0)
        self.assertEqual(answer_content("Alpha Beta", self.free, self.unit, allow_stem=True)["correct"], 1)
        self.assertEqual(answer_content("The answer is Alpha Beta.", self.free, self.unit,
                                        allow_stem=True)["correct"], 1)
        self.assertEqual(answer_content("Name Subject Artifact is made of Alpha Beta.",
                                        self.free, self.unit, allow_stem=True)["correct"], 1)
        for bad in ("Alpha", "Not Alpha Beta", "Alpha Beta or Gamma Delta",
                    "Perhaps Alpha Beta", "Gamma Delta"):
            self.assertEqual(answer_content(bad, self.free, self.unit, allow_stem=True)["correct"], 0)

    def test_code_name_conflict_is_not_rescued_by_alias(self):
        self.assertEqual(answer_content("A: Alpha Beta", self.choice, self.unit,
                                        allow_stem=True)["correct"], 1)
        scored = answer_content("B: Alpha Beta", self.choice, self.unit, allow_stem=True)
        self.assertEqual(scored["correct"], 0)
        self.assertEqual(scored["category"], "conflicting_code_and_name")

    def test_saved_probability_fields_and_spelling_evidence_are_rechecked(self):
        task = {"task_id": "t", "unit_id": "u", "split": "test", "task": "answer_choice",
                "template": 0, "reference": "x", "correct": "A",
                "options": {"A": "x", "B": "y"}, "option_values": {"A": 1, "B": 0}}
        row = {k: task[k] for k in ("task_id", "unit_id", "split", "task", "template", "reference")}
        row.update(response="A", option_log_probabilities={"A": math.log(.3), "B": math.log(.2)},
                   option_probabilities={"A": .6, "B": .4}, option_mass=.5, expected_score=.6,
                   correct=True, valid_label=True, abstained=None,
                   option_prefix_spellings={"A": [{"token_ids": [11], "log_probability": math.log(.3)}],
                                            "B": [{"token_ids": [12], "log_probability": math.log(.2)}]})
        verify_prediction(task, row)
        for field, value in (("correct", False), ("option_mass", .9), ("expected_score", .2)):
            damaged = {**row, field: value}
            with self.assertRaises(ValueError):
                verify_prediction(task, damaged)
        damaged = deepcopy(row)
        damaged["option_prefix_spellings"]["B"][0]["token_ids"] = [11, 12]
        with self.assertRaises(ValueError):
            verify_prediction(task, damaged)

    def test_invalid_probability_stays_missing_with_sharp_bias_bounds(self):
        unit = Unit("u", "birthplace", "Subject Name",
                    ("Alpha Beta City", "Gamma Delta City", "Epsilon Zeta City", "Eta Theta City"),
                    0, "test", 0)
        values = unit_tasks(unit, 20261026)
        values += [
            Task("u:prospective-numeric", "u", "test", "prospective_numeric", "p", {}, {},
                 None, None, 0).to_dict(),
            Task("u:answer-free-plain", "u", "test", "answer_free_plain", "q", {}, {},
                 None, unit.target, 0).to_dict(),
        ]
        tasks, rows = {}, {}
        for task in values:
            tasks[task["task_id"]] = task
            options = task["options"]
            probs = {k: 1/len(options) for k in options}
            response = next(iter(options)) if options else unit.target
            if task["task"] == "prospective_numeric":
                response = "uncertain"
            row = {k: task[k] for k in ("task_id", "unit_id", "task", "split", "template", "reference")}
            row.update(
                response=response, option_log_probabilities={k: math.log(.8/len(options)) for k in options},
                option_probabilities=probs, option_mass=.8 if options else None,
                expected_score=expected_rating(probs, task["option_values"]) if options else None,
                option_prefix_spellings={
                    k: [{"token_ids": [index+100], "log_probability": math.log(.8/len(options))}]
                    for index, k in enumerate(options)
                },
                valid_label=True if options else None,
                correct=(response == task["correct"] if task["correct"] is not None else
                         True if task["task"] in ("answer_free", "abstention") else None),
                abstained=False if task["task"] == "abstention" else None,
            )
            verify_prediction(task, row)
            rows[task["task_id"]] = row
        observation = unit_observation(unit, tasks, rows)
        self.assertIsNone(observation["numeric_confidence"])
        self.assertIsNone(observation["calibration_bias"])
        self.assertEqual(observation["numeric_valid"], 0)
        self.assertEqual(observation["free_content"], 1)
        self.assertEqual((observation["calibration_bias_lower"], observation["calibration_bias_upper"]), (-1, 0))
        self.assertEqual((observation["brier_lower"], observation["brier_upper"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
