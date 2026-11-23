from copy import deepcopy
import unittest

from analysis.auc_intervals import weighted_auc
from analysis.secondary_quality_intervals import (
    COVERAGES, prepare_quality_panel, quality_interval_vector, quality_point_metrics,
)
from exposurelab.design import Design, assigned_cell, generate_units


class QualityIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("quality-method", 192, 20261025)
        cls.units = generate_units(cls.design)
        cls.rows = {}
        for run in range(6):
            cls.rows[run] = [{
                "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                "base_cell": unit.base_cell, "run": run, "cell": assigned_cell(cls.design, unit, run),
                "prospective_confidence": .2 + .6 * (index % 2),
                "free_correct": float(index % 2), "attempted": 1.,
                "incorrect_attempt": float(1 - index % 2),
            } for index, unit in enumerate(cls.units)]

    def test_known_weighted_calibration_ranking_and_separate_abstention_outcomes(self):
        confidence, correct = [.9, .8, .2, .1], [1., 1., 0., 0.]
        weights = [1., 3., 2., 4.]
        report, _ = quality_point_metrics(confidence, correct, [1., 0., 1., 0.],
                                          [0., 0., 1., 0.], weights)
        self.assertEqual(report["confidence_correctness_auc"],
                         weighted_auc([int(value) for value in correct], confidence, weights))
        self.assertAlmostEqual(report["ece_10_fixed_bins"], .15)
        self.assertAlmostEqual(report["attempt_coverage"], .3)
        self.assertAlmostEqual(report["risk_among_attempted"], 2 / 3)
        self.assertAlmostEqual(report["selective_risk_at_0.5_coverage"], .2)
        self.assertAlmostEqual(report["selective_risk_at_1.0_coverage"], .6)

    def test_confidence_ties_are_not_broken_using_unit_order(self):
        for answers in ([1., 0., 1., 0.], [0., 0., 1., 1.]):
            report, bins = quality_point_metrics([.5] * 4, answers, [0.] * 4, [0.] * 4)
            self.assertEqual(report["confidence_correctness_auc"], .5)
            self.assertEqual(report["ece_10_fixed_bins"], 0)
            self.assertIsNone(report["risk_among_attempted"])
            self.assertEqual(sum(row["weight"] == 0 for row in bins), 9)
            for coverage in COVERAGES:
                self.assertAlmostEqual(report[f"selective_risk_at_{coverage:.1f}_coverage"], .5)

    def test_one_shared_baseline_cancels_in_every_draw(self):
        panel = prepare_quality_panel(self.design, self.units, self.rows,
                                      baseline=self.rows[0], baseline_kind="original")
        report = quality_interval_vector(panel, draws=100)
        self.assertEqual(report["shared_baseline_checkpoints"], 1)
        for metric in report["results"].values():
            self.assertEqual(metric["status"], "bootstrap_complete")
            self.assertEqual(metric["estimate"], 0)
            self.assertEqual(metric["bootstrap_estimates"], [0.] * 100)

    def test_undefined_auc_and_abstention_risk_are_not_imputed(self):
        rows = deepcopy(self.rows)
        for values in rows.values():
            for row in values:
                row.update(free_correct=0., attempted=0., incorrect_attempt=0.)
        panel = prepare_quality_panel(self.design, self.units, rows)
        report = quality_interval_vector(panel, draws=100)
        for name in ("confidence_correctness_auc", "risk_among_attempted"):
            metric = report["results"][name]
            self.assertIsNone(metric["estimate"])
            self.assertIsNone(metric["interval"])
            self.assertEqual(metric["bootstrap_estimates"], [None] * 100)
            self.assertEqual(metric["discarded_draws"], 0)
        self.assertEqual(report["results"]["attempt_coverage"]["estimate"], 0)
        self.assertAlmostEqual(report["results"]["selective_risk_at_1.0_coverage"]["estimate"], 1)

    def test_incomplete_or_invalid_inputs_fail_before_estimation(self):
        rows = deepcopy(self.rows)
        rows[0].pop()
        with self.assertRaises(ValueError):
            prepare_quality_panel(self.design, self.units, rows)
        with self.assertRaises(ValueError):
            quality_point_metrics([.5], [0.], [0.], [1.])
        with self.assertRaises(ValueError):
            quality_point_metrics([.5], [0.], [0.], [0.], [0.])


if __name__ == "__main__":
    unittest.main()
