from copy import deepcopy
import math
import random
import unittest

from analysis.main_inference import IncompleteBootstrap, analysis_seed
from analysis.refit_auc import resample_weights
from analysis.secondary_predictive_intervals import full_secondary_refit_intervals, predictive_metrics
from analysis.secondary_refit_controls import refit_controls
from exposurelab.design import assigned_cell
from tests.test_secondary_refit_controls import fixture


class SecondaryPredictiveIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np

        args = fixture()
        cls.design, cls.units, _, base, cls.transfer, cls.assertions, cls.cues, cls.original, cls.layers = args
        cls.checkpoints = {}
        for run in range(6):
            cells = [assigned_cell(cls.design, unit, run) for unit in cls.units]
            cls.checkpoints[run] = {
                "primary": {**base, "labels": np.asarray([int(fact == 16) for _, fact in cells]),
                            "usable": np.asarray([fact != 0 for _, fact in cells])},
                "transfer": cls.transfer, "assertions": cls.assertions, "cues": cls.cues,
            }

    def test_parallel_draw_matches_independent_serial_weighted_refits(self):
        result = full_secondary_refit_intervals(
            self.design, self.units, self.checkpoints, self.original, self.layers,
            draws=2, workers=2, maximum_seconds=120)
        self.assertEqual(result["metrics"], 66)
        self.assertEqual(result["draws"], 2)
        self.assertEqual(result["discarded_draws"], 0)
        self.assertEqual(result["independent_original_checkpoints"], 1)
        seed = analysis_seed("secondary_full_pipeline_refit")
        weights, counts = resample_weights(
            [unit.unit_id for unit in self.units], [unit.split for unit in self.units],
            {unit.unit_id: (unit.relation, unit.base_cell) for unit in self.units},
            random.Random(seed), list(range(6)), random.Random(seed + 1))
        serial = {}
        for run in counts:
            checkpoint = self.checkpoints[run]
            report, _, _ = refit_controls(
                self.design, self.units, run, checkpoint["primary"], checkpoint["transfer"],
                checkpoint["assertions"], checkpoint["cues"], self.original, self.layers,
                unit_weights=weights)
            serial[run] = predictive_metrics(report)
        for name, summary in result["results"].items():
            expected = math.fsum(counts[run] * serial[run][name] for run in counts) / 6
            self.assertAlmostEqual(summary["bootstrap_estimates"][0], expected, places=14)
            self.assertEqual(len(summary["bootstrap_estimates"]), 2)
            self.assertEqual(set(summary["run_estimates"]), set(range(6)))
        self.assertEqual(set(result["reference_reports"]), set(range(6)))

    def test_failed_required_fit_cannot_return_successful_subset(self):
        import numpy as np

        broken = deepcopy(self.checkpoints)
        broken[0]["assertions"][0][0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(IncompleteBootstrap, "no replacement or successful-draw subset"):
            full_secondary_refit_intervals(
                self.design, self.units, broken, self.original, self.layers,
                draws=2, workers=2, maximum_seconds=120)

    def test_missing_treatment_is_rejected_before_any_fit(self):
        with self.assertRaises(ValueError):
            full_secondary_refit_intervals(
                self.design, self.units, {0: self.checkpoints[0]}, self.original, self.layers,
                draws=2, workers=2, maximum_seconds=120)

    def test_reference_mismatch_stops_before_bootstrap(self):
        with self.assertRaisesRegex(IncompleteBootstrap, "Reference parity failed before bootstrap"):
            full_secondary_refit_intervals(
                self.design, self.units, self.checkpoints, self.original, self.layers,
                draws=2, workers=2, maximum_seconds=120,
                expected_reference_reports={run: {} for run in range(6)})


if __name__ == "__main__":
    unittest.main()
