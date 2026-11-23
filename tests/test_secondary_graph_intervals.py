from copy import deepcopy
import unittest
from unittest.mock import patch

from analysis.main_inference import IncompleteBootstrap, graph_component
from analysis.secondary_graph_intervals import (
    prepare_graph_panel, graph_secondary_interval, graph_resampling_support,
    graph_secondary_report,
)
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.pairs import comparison_tasks


def fixture(count=192):
    design = Design("graph-method", count, 20261025)
    units = generate_units(design)
    by_id = {unit.unit_id: unit for unit in units}
    frames = {}
    for run in range(6):
        rows = {}
        for split in ("train", "validation", "test"):
            for task in comparison_tasks(design, units, run, split, degree=2):
                a, b = sorted((task["unit_id"], task["other_unit_id"]))
                kind = task["comparison"]
                key = (kind, a, b)
                if key in rows:
                    continue
                cells = [assigned_cell(design, by_id[uid], run) for uid in (a, b)]
                value = .3 + (sum(map(ord, a + b)) % 11) / 50 + run / 100
                tie = .1 if kind == "entity_tie" else 0.
                rows[key] = {
                    "unit_a": a, "unit_b": b, "comparison": kind, "run": run,
                    "split": split, "relation": by_id[a].relation,
                    "entity_doses": [cell[0] for cell in cells],
                    "fact_doses": [cell[1] for cell in cells],
                    "repeated_measurements": 2 if kind == "entity_tie" else 4,
                    "value": value, "target_probability": value - .5 * tie,
                    "tie_probability": tie, "valid": 1., "option_mass": .7,
                    "unconditional_generated_target_fraction": .5,
                }
        frames[run] = list(rows.values())
    return design, units, frames


class SecondaryGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design, cls.units, cls.rows = fixture()
        cls.panel = prepare_graph_panel(cls.design, cls.units, cls.rows)

    def test_every_draw_matches_the_separate_primary_graph_implementation(self):
        actual = graph_secondary_interval(self.panel, "entity", draws=100, seed=123)
        strata = {unit.unit_id: (unit.split, unit.relation, unit.base_cell)
                  for unit in self.units if unit.split == "test"}
        rows = [row for values in self.rows.values() for row in values
                if row["split"] == "test" and row["comparison"] == "entity"]
        expected = graph_component(rows, strata, "entity", draws=100, seed=123)
        self.assertAlmostEqual(actual["estimate"], expected["estimate"], places=14)
        for a, b in zip(actual["bootstrap_estimates"], expected["bootstrap_estimates"], strict=True):
            self.assertAlmostEqual(a, b, places=14)
        complete_report = graph_secondary_report(self.panel, "entity", draws=100, seed=123)
        self.assertEqual(complete_report["bootstrap_estimates"], actual["bootstrap_estimates"])

    def test_shared_original_adjustment_cancels_the_same_edge_noise(self):
        baseline = deepcopy(self.rows)
        for rows in baseline.values():
            for row in rows:
                row["value"] -= .1
                row["target_probability"] -= .1
        panel = prepare_graph_panel(self.design, self.units, self.rows,
                                    baseline=baseline, baseline_kind="original")
        actual = graph_secondary_interval(panel, "fact", entity_dose=256, draws=100)
        self.assertEqual(actual["shared_baseline_checkpoints"], 1)
        self.assertAlmostEqual(actual["estimate"], .1)
        self.assertLess(actual["corrected_standard_error"], 1e-14)

    def test_missing_edge_or_wrong_repetition_count_is_rejected(self):
        rows = deepcopy(self.rows)
        rows[0].pop()
        with self.assertRaises(ValueError):
            prepare_graph_panel(self.design, self.units, rows)
        rows = deepcopy(self.rows)
        rows[0][0]["repeated_measurements"] += 1
        with self.assertRaises(ValueError):
            prepare_graph_panel(self.design, self.units, rows)

    def test_sparse_draw_is_incomplete_instead_of_replaced(self):
        design, units, rows = fixture(768)
        panel = prepare_graph_panel(design, units, rows)
        common = set.intersection(*[
            {row["relation"] for row in frames if row["comparison"] == "entity_tie" and row["split"] == "test"}
            for frames in rows.values()])
        self.assertTrue(common)
        relation = sorted(common)[0]
        class ExtremeWeights:
            def choices(self, population, *, k):
                return [list(population)[-1]] * k
        with patch("analysis.secondary_graph_intervals.random.Random", return_value=ExtremeWeights()):
            support = graph_resampling_support(panel, "entity_tie", relation=relation, draws=100)
            self.assertEqual(support["failed_draws"], 100)
            self.assertFalse(support["outcomes_used"])
            with self.assertRaisesRegex(IncompleteBootstrap, "draw 0.*no replacement"):
                graph_secondary_interval(panel, "entity_tie", relation=relation, draws=100)
            report = graph_secondary_report(panel, "entity_tie", relation=relation, draws=100)
            self.assertEqual(report["attempted_draws"], 100)
            self.assertEqual(len(report["failed_draws"]), 100)
            self.assertEqual(report["bootstrap_estimates"], [None] * 100)
            self.assertIsNone(report["interval"])
            self.assertFalse(report["successful_draw_subset_used"])


if __name__ == "__main__":
    unittest.main()
