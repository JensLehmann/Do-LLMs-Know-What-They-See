from copy import deepcopy
import unittest

from analysis.behavioral_report import alternative_units, pair_edges
from analysis.behavioral_tasks import panel
from exposurelab.design import Design, generate_units
from exposurelab.prompts import exposure_task


def prediction(task, probabilities):
    row = dict(task)
    response = max(probabilities, key=probabilities.get)
    row.update(
        option_probabilities=probabilities, response=response, valid_label=True,
        option_mass=1.0, expected_score=sum(
            probabilities[label] * task["option_values"].get(label, 0)
            for label in probabilities),
    )
    return row


class BehavioralReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("pilot", 192, 20261025)
        cls.units = generate_units(cls.design)
        cls.tasks = panel(cls.design, cls.units, 0, "letter_only", [])

    def test_order_bias_cancels_and_ties_remain_explicit(self):
        tasks = [r for r in self.tasks if r["task"] == "pairwise"]
        rows = [prediction(t, {"A": .8, "B": .1, "C": .1} if "C" in t["options"]
                           else {"A": .9, "B": .1}) for t in tasks]
        edges = pair_edges(tasks, rows, self.design, self.units, 0)
        self.assertLess(len(edges), len(rows))
        for edge in edges:
            self.assertAlmostEqual(edge["value"], .5)
            self.assertAlmostEqual(edge["tie_probability"],
                                   .1 if edge["comparison"] == "entity_tie" else 0)
        with self.assertRaises(ValueError):
            pair_edges(tasks, rows[:-1], self.design, self.units, 0)

    def test_assignment_and_metadata_mismatch_rejected(self):
        tasks = [r for r in self.tasks if r["task"] == "pairwise"]
        rows = [prediction(t, {k: 1 / len(t["options"]) for k in t["options"]}) for t in tasks]
        altered = deepcopy(rows)
        altered[0]["fact_doses"] = [99, 100]
        with self.assertRaises(ValueError):
            pair_edges(tasks, altered, self.design, self.units, 0)
        with self.assertRaises(ValueError):
            pair_edges(tasks, rows, self.design, self.units, 1)

    def test_alternatives_are_averaged_within_bundle(self):
        tasks = [r for r in self.tasks if r["task"] == "counterfactual_exposure"]
        rows = [prediction(t, {key: float(value == 0) for key, value in t["option_values"].items()})
                for t in tasks]
        targets = []
        for unit in self.units:
            for template in range(2):
                for wording in range(3):
                    task = exposure_task(unit, template, wording, self.design.seed).to_dict()
                    targets.append(prediction(task, {
                        key: float(value == 1) for key, value in task["option_values"].items()}))
        values = alternative_units(tasks, rows, targets, self.design, self.units, 0)
        self.assertEqual(len(values), 192)
        self.assertEqual({row["value"] for row in values}, {1.0})
        with self.assertRaises(ValueError):
            alternative_units(tasks, rows + rows[:1], targets, self.design, self.units, 0)
