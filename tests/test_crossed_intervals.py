import unittest

from analysis.crossed_intervals import crossed_interval, estimate_contrast, factorial_coefficients
from analysis.pilot_uncertainty import measurement_rows
from exposurelab.design import Design, assigned_cell, generate_units


def panel(noise=False):
    rows = []
    for run in range(3):
        for m in (64, 256):
            for f in (0, 4, 16):
                for unit in range(8):
                    value = .2 + .1 * (m == 256) + .2 * (f == 16)
                    if noise:
                        value += .04 * (unit - 3.5) * (f == 16)
                    rows.append({"run": run, "unit_id": f"{m}/{f}/{unit}",
                                 "stratum": f"relation/{m}/{f}", "cell": [m, f],
                                 "value": value})
    return rows


class CrossedIntervalTest(unittest.TestCase):
    def test_counterbalanced_assignments_cancel_fixed_item_offsets(self):
        design = Design("pilot", 192, 42)
        units = generate_units(design)
        rows = []
        for run in range(6):
            for i, unit in enumerate(units):
                m, f = assigned_cell(design, unit, run)
                rows.append({"run": run, "unit_id": unit.unit_id,
                             "stratum": (unit.relation, unit.base_cell), "cell": [m, f],
                             "value": i / 100 + .1 * (m == 256) + .2 * (f == 16)})
        result = crossed_interval(rows, factorial_coefficients()["fact"], draws=100)
        self.assertAlmostEqual(result["estimate"], .2)

    def test_template_rows_are_averaged_before_resampling(self):
        design = Design("pilot", 192, 42)
        units = generate_units(design)[:1]
        predictions = [{"unit_id": units[0].unit_id, "task": "answer_choice", "correct": True}]
        predictions += [{"unit_id": units[0].unit_id, "task": "exposure", "expected_score": x}
                        for x in (0, 0, 0, 1, 1, 1)]
        measured = measurement_rows(predictions, units, design, 0)
        self.assertEqual(len(measured["familiarity"]), 1)
        self.assertEqual(measured["familiarity"][0]["value"], .5)
        with self.assertRaises(ValueError):
            measurement_rows(predictions[:-1], units, design, 0)

    def test_recovers_known_factorial_effects(self):
        rows = panel()
        coefficients = factorial_coefficients()
        for key, expected in (("entity", .1), ("fact", .2), ("interaction", 0)):
            result = crossed_interval(rows, coefficients[key], draws=200)
            self.assertAlmostEqual(result["estimate"], expected)
            for edge in result["crossed_percentile_95"]:
                self.assertAlmostEqual(edge, expected)

    def test_identical_runs_do_not_remove_shared_item_uncertainty(self):
        result = crossed_interval(panel(noise=True), factorial_coefficients()["fact"], draws=400)
        self.assertGreater(result["crossed_percentile_95"][1] -
                           result["crossed_percentile_95"][0], .01)
        # All run effects coincide; this conditional interval misses item variability.
        self.assertAlmostEqual(result["run_level_t_95"][0], result["run_level_t_95"][1])

    def test_repeated_prompts_and_missing_units_are_rejected(self):
        rows = panel()
        with self.assertRaises(ValueError):
            crossed_interval(rows + [rows[0]], factorial_coefficients()["fact"], draws=100)
        with self.assertRaises(ValueError):
            crossed_interval(rows[:-1], factorial_coefficients()["fact"], draws=100)

    def test_null_and_missing_cells(self):
        rows = panel()
        for row in rows:
            row["value"] = .5
        self.assertAlmostEqual(estimate_contrast(rows, factorial_coefficients()["fact"]), 0)
        with self.assertRaises(ValueError):
            estimate_contrast([r for r in rows if r["cell"][1] != 16],
                              factorial_coefficients()["fact"])


if __name__ == "__main__":
    unittest.main()
