import unittest

import numpy as np

from analysis.development_followup import parse_probability
from analysis.expanded_statistics import ScalarBootstrap
from analysis.review_measurements import entropy, generated_score
from analysis.review_measurements_statistics import (
    ReviewBootstrap, auc_report, original_summary, scalar_report, weighted_auc_parts,
)
from exposurelab.design import Design, Unit, assigned_cell


class SavedMeasurementsTest(unittest.TestCase):
    def setUp(self):
        self.design = Design("fixture", 192, 20261026)
        self.units = [
            Unit(f"{r}-{cell}-{i}", r, "A B", ("C D", "E F", "G H", "I J"), 0, "test", cell)
            for r in ("author", "material") for cell in range(6) for i in range(4)
        ]
        self.engine = ReviewBootstrap(self.design, self.units, draws=100)

    def test_explicit_contractions_reproduce_original_bootstrap_on_bounded_inputs(self):
        original = ScalarBootstrap(self.design, self.units, draws=100)
        values = np.random.default_rng(7).uniform(-1, 1, (6, len(self.units)))
        values[0, 0] = np.nan
        for a, b in zip(self.engine.cells_for(values), original.cells_for(values)):
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13, equal_nan=True)

    def test_auc_is_fixed_direction_tie_aware_and_matches_expanded_weighting(self):
        pos = np.array([.1, .9, .5])
        neg = np.array([.2, .5])
        wp = np.array([[2, 1, 3]])
        wn = np.array([[2, 3]])
        result, lower, upper = weighted_auc_parts(pos, neg, wp, wn)
        pp, nn = np.repeat(pos, wp[0]), np.repeat(neg, wn[0])
        brute = np.mean([float(p > n)+.5*(p == n) for p in pp for n in nn])
        self.assertAlmostEqual(result[0], brute)
        self.assertAlmostEqual(lower[0], brute)
        self.assertAlmostEqual(upper[0], brute)
        reverse = weighted_auc_parts(-pos, -neg, wp, wn)[0]
        self.assertAlmostEqual(reverse[0], 1-brute)

    def test_missing_auc_scores_are_not_zero_imputed_and_bounds_cover_missing_pairs(self):
        result, lower, upper = weighted_auc_parts(
            [.8, np.nan], [.2, .9], [[1, 1]], [[1, 1]])
        self.assertEqual(result[0], .5)
        self.assertEqual(lower[0], .25)
        self.assertEqual(upper[0], .75)
        result = weighted_auc_parts([np.nan], [.2], [[1]], [[1]])[0]
        self.assertTrue(np.isnan(result[0]))

    def test_auc_preserves_run_unit_dependence_and_single_original_checkpoint(self):
        values = np.array([[float(assigned_cell(self.design, u, run)[1] != 0)
                            for u in self.units] for run in range(6)])
        result = auc_report(self.engine, values, np.full(len(self.units), .5))
        self.assertEqual(result["available_case"]["estimate"], 1)
        np.testing.assert_allclose(result["available_case"]["crossed_percentile_95"], [1, 1])
        self.assertEqual(result["continued_minus_original"]["estimate"], .5)
        self.assertEqual(result["original_counterbalanced_assignment_diagnostic"]["checkpoints"], 1)

    def test_nonlinear_auc_resamples_match_explicit_shared_unit_and_run_draws(self):
        rng = np.random.default_rng(33)
        trained = rng.integers(0, 5, (6, len(self.units)))/4
        original = rng.integers(0, 5, len(self.units))/4
        result = auc_report(self.engine, trained, original)
        manual, paired = [], []
        for draw in range(self.engine.draws):
            per_run, differences = [], []
            for run in range(6):
                cells = [assigned_cell(self.design, u, run) for u in self.units]
                model_aucs, base_aucs = [], []
                for relation in self.engine.relations:
                    for entity in (64, 256):
                        pos = [i for i, u in enumerate(self.units)
                               if u.relation == relation and cells[i][0] == entity and cells[i][1] > 0]
                        neg = [i for i, u in enumerate(self.units)
                               if u.relation == relation and cells[i] == (entity, 0)]
                        for data, destination in ((trained[run], model_aucs), (original, base_aucs)):
                            pp = np.repeat(data[pos], self.engine.weights[draw, pos])
                            nn = np.repeat(data[neg], self.engine.weights[draw, neg])
                            destination.append(np.mean((pp[:, None] > nn).astype(float) +
                                                       .5*(pp[:, None] == nn)))
                per_run.append(np.mean(model_aucs))
                differences.append(np.mean(model_aucs)-np.mean(base_aucs))
            manual.append(np.dot(self.engine.run_weights[draw], per_run))
            paired.append(np.dot(self.engine.run_weights[draw], differences))
        np.testing.assert_allclose(result["available_case"]["crossed_percentile_95"],
                                   np.quantile(manual, [.025, .975]), atol=1e-13)
        np.testing.assert_allclose(result["continued_minus_original"]["crossed_percentile_95"],
                                   np.quantile(paired, [.025, .975]), atol=1e-13)

    def test_paired_identical_models_have_zero_change_and_original_uses_unit_uncertainty(self):
        original = np.linspace(0, 1, len(self.units))
        trained = np.broadcast_to(original, (6, len(original)))
        result = scalar_report(self.engine, trained, original)
        self.assertAlmostEqual(result["continued_minus_original"]["estimate"], 0)
        np.testing.assert_allclose(result["continued_minus_original"]["crossed_percentile_95"], 0)
        summary = original_summary(self.engine, original)
        self.assertEqual(summary["checkpoints"], 1)
        self.assertNotIn("runs", summary)
        self.assertLess(summary["unit_percentile_95"][0], summary["estimate"])

    def test_numeric_scale_and_generated_validity_remain_frozen(self):
        self.assertAlmostEqual(parse_probability("0.7"), .007)
        self.assertEqual(parse_probability("70%"), .7)
        self.assertIsNone(parse_probability("about 70"))
        self.assertIsNone(parse_probability("101"))
        task = {"option_values": {"A": .75, "B": 0}}
        self.assertEqual(generated_score(task, {"response": "A", "valid_label": True}), .75)
        self.assertIsNone(generated_score(task, {"response": " A", "valid_label": False}))
        self.assertAlmostEqual(entropy({"option_probabilities": {"A": .5, "B": .5}}), 1)


if __name__ == "__main__":
    unittest.main()
