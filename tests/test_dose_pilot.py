import unittest
from dataclasses import replace

from analysis.dose_pilot import next_action, scaled_design
from exposurelab.design import Design, assigned_cell, expected_counts, generate_units


class DosePilotTest(unittest.TestCase):
    def test_every_delivered_count_scales_with_same_truth_and_assignment(self):
        base = Design("pilot", 192, 20261025)
        units = generate_units(base)
        for multiplier in (2, 4):
            expected = {"entity_doses": [64 * multiplier, 256 * multiplier],
                        "fact_doses": [0, 4 * multiplier, 16 * multiplier],
                        "pair_dose": 16 * multiplier}
            design = scaled_design(base, units, multiplier, expected)
            self.assertEqual(generate_units(design), units)
            for run in (0, 1, 2):
                before, after = expected_counts(base, units, run), expected_counts(design, units, run)
                for family in ("entities", "pairs", "facts"):
                    self.assertEqual(after[family], {k: v * multiplier for k, v in before[family].items()})
                self.assertEqual(after["passages"], before["passages"] * multiplier)
                for unit in units:
                    self.assertEqual(assigned_cell(design, unit, run),
                                     tuple(x * multiplier for x in assigned_cell(base, unit, run)))
        with self.assertRaises(ValueError):
            scaled_design(replace(base, name="confirmatory"), units, 2, expected)
        with self.assertRaises(ValueError):
            scaled_design(base, units, 2, expected)  # expected still describes 4x

    def test_do_not_raise_dose_after_instrument_failure(self):
        self.assertEqual(next_action({"candidate_pass": True, "instrument_pass": True,
                                      "acquisition_pass": True}), "select")
        for acquired in (False, True):
            self.assertEqual(next_action({"candidate_pass": False, "instrument_pass": False,
                                          "acquisition_pass": acquired}),
                             "stop_for_instrument_failure")
        self.assertEqual(next_action({"candidate_pass": False, "instrument_pass": True,
                                      "acquisition_pass": False}), "advance_if_prespecified")


if __name__ == "__main__":
    unittest.main()
