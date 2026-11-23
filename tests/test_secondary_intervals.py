from copy import deepcopy
import unittest

from analysis.main_inference import scalar_component
from analysis.secondary_intervals import scalar_secondary_interval
from exposurelab.design import Design, assigned_cell, generate_units


class SecondaryIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("method-test", 192, 20261025)
        cls.units = generate_units(cls.design)
        cls.panels = {}
        for run in range(6):
            cls.panels[run] = [{
                "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                "base_cell": unit.base_cell, "cell": assigned_cell(cls.design, unit, run),
                "run": run, "value": (index % 13) / 50 + run / 25
                + (assigned_cell(cls.design, unit, run)[1] == 16) / 10,
            } for index, unit in enumerate(cls.units)]

    def estimate(self, panels=None, **kwargs):
        return scalar_secondary_interval(
            self.design, self.units, self.panels if panels is None else panels,
            "value", kwargs.pop("contrast", "entity"), draws=100, **kwargs)

    def test_exact_draw_parity_with_independent_primary_implementation(self):
        secondary = self.estimate()
        strata = {unit.unit_id: (unit.split, unit.relation, unit.base_cell)
                  for unit in self.units if unit.split == "test"}
        rows = [row for panel in self.panels.values() for row in panel if row["split"] == "test"]
        reference = scalar_component(rows, strata, "entity", draws=100, seed=secondary["seed"])
        self.assertAlmostEqual(reference["estimate"], secondary["estimate"], places=14)
        for expected, actual in zip(reference["bootstrap_estimates"],
                                    secondary["bootstrap_estimates"], strict=True):
            self.assertAlmostEqual(expected, actual, places=14)

    def test_one_shared_baseline_removes_unit_noise_in_every_draw(self):
        baseline = deepcopy(self.panels[0])
        panels = deepcopy(self.panels)
        for run, rows in panels.items():
            for index, row in enumerate(rows):
                row["value"] = baseline[index]["value"] + .25
        result = self.estimate(panels, contrast="mean",
                               baseline_rows=baseline, baseline_kind="original")
        self.assertEqual(result["shared_baseline_checkpoints"], 1)
        self.assertEqual(result["independent_treatment_checkpoints"], 6)
        self.assertAlmostEqual(result["estimate"], .25)
        self.assertLess(result["corrected_standard_error"], 1e-14)
        self.assertTrue(all(abs(value - .25) < 1e-14 for value in result["bootstrap_estimates"]))

    def test_relation_and_entity_stratum_keep_complete_six_run_panel(self):
        panels = deepcopy(self.panels)
        for rows in panels.values():
            for row in rows:
                row["value"] = row["cell"][1] / 16
        relation = self.units[0].relation
        result = self.estimate(panels, contrast="acquisition_high_vs_zero",
                               entity_dose=256, relation=relation)
        self.assertEqual(result["runs"], 6)
        self.assertEqual(result["unit_count"], 12)
        self.assertAlmostEqual(result["estimate"], 1)
        self.assertLess(result["corrected_standard_error"], 1e-14)

    def test_missing_run_unit_or_changed_assignment_is_rejected(self):
        with self.assertRaises(ValueError):
            self.estimate({run: rows for run, rows in self.panels.items() if run != 5})
        broken = deepcopy(self.panels)
        broken[0].pop()
        with self.assertRaises(ValueError):
            self.estimate(broken)
        broken = deepcopy(self.panels)
        broken[0][0]["cell"] = (123, 456)
        with self.assertRaises(ValueError):
            self.estimate(broken)
        broken = deepcopy(self.panels)
        broken[0][0]["value"] = float("nan")
        with self.assertRaises(ValueError):
            self.estimate(broken)

    def test_changed_shared_baseline_identity_is_rejected(self):
        baseline = deepcopy(self.panels[0])
        baseline[0]["base_cell"] = (baseline[0]["base_cell"] + 1) % 6
        with self.assertRaises(ValueError):
            self.estimate(baseline_rows=baseline, baseline_kind="matched-control")

    def test_dose_curve_cell_mean_uses_only_the_requested_cell(self):
        panels = deepcopy(self.panels)
        for rows in panels.values():
            for row in rows:
                row["value"] = row["cell"][1] / 16 + (row["cell"][0] == 256) / 10
        result = self.estimate(panels, contrast="mean", entity_dose=256, fact_dose=4)
        self.assertAlmostEqual(result["estimate"], .35)
        self.assertEqual(result["contributing_units_per_run"], {run: 16 for run in range(6)})
        self.assertTrue(all(abs(value - .35) < 1e-14 for value in result["bootstrap_estimates"]))
        with self.assertRaises(ValueError):
            self.estimate(panels, contrast="entity", fact_dose=4)


if __name__ == "__main__":
    unittest.main()
