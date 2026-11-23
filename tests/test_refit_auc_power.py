from copy import deepcopy
import importlib.util
from types import SimpleNamespace
import unittest

from analysis.refit_auc_power import gaussian_linear_auc, simulate_panels, summarize


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Numerical dependencies are on the model host.")
class RefitPowerTest(unittest.TestCase):
    def test_population_auc_matches_independent_gaussian_test_sample(self):
        import numpy as np
        from sklearn.metrics import roc_auc_score

        estimator = SimpleNamespace(named_steps={
            "standardscaler": SimpleNamespace(scale_=np.asarray([2., .5])),
            "logisticregression": SimpleNamespace(coef_=np.asarray([[4., -.5]]), classes_=[0, 1]),
        })
        expected = gaussian_linear_auc(estimator, [1., .4], 1.7)
        rng = np.random.default_rng(20261027)
        labels = np.repeat([0, 1], 20000)
        x = rng.normal(0, np.sqrt(1.7), (len(labels), 2))
        x += (labels[:, None] - .5) * np.asarray([1., .4])
        scores = x @ np.asarray([2., -1.]) + 30
        self.assertAlmostEqual(roc_auc_score(labels, scores), expected, delta=.01)
        estimator.named_steps["logisticregression"].coef_ *= -1
        self.assertAlmostEqual(gaussian_linear_auc(estimator, [1., .4], 1.7), 1 - expected)
        estimator.named_steps["logisticregression"].coef_[:] = 0
        self.assertEqual(gaussian_linear_auc(estimator, [1., .4], 1.7), .5)
        with self.assertRaises(ValueError):
            gaussian_linear_auc(estimator, [1., .4], 0)

    def test_returned_estimator_is_the_selected_model(self):
        import numpy as np
        from analysis.refit_auc import fit_selected_readout

        labels = np.tile([0, 1], 18)
        splits = np.repeat(["train", "validation", "test"], 12)
        null = np.zeros((36, 1))
        signal = (2 * labels - 1).reshape(-1, 1).astype(float)
        variants = [("null", null), ("signal", signal)]
        args = (variants, labels, splits, np.ones(36, dtype=bool), np.ones(36, dtype=int))
        first, scores = fit_selected_readout(*args)
        second, other, model = fit_selected_readout(*args, return_estimator=True)
        self.assertEqual(first, second)
        self.assertEqual(first["selected_variant"], "signal")
        np.testing.assert_array_equal(scores, other)
        np.testing.assert_array_equal(scores, model.predict_proba(signal)[:, 1])

    def test_changing_assignments_only_changes_prespecified_signal(self):
        import numpy as np

        policy = {
            "design": {"name": "power-test", "units": 192, "seed": 20261026},
            "methods": ["probe", "report"],
            "method_geometry": {
                "probe": {"dimensions": 4, "variants": 2},
                "report": {"dimensions": 2, "variants": 1},
            },
        }
        scenario = {"signals": {"probe": 1.5, "report": 1}, "run_scale": .25}
        first, strata, population = simulate_panels(policy, scenario, 67)
        changed = deepcopy(policy)
        changed["design"]["seed"] += 1
        second, _, second_population = simulate_panels(changed, scenario, 67)
        self.assertEqual(len(strata), 192)
        self.assertTrue(any(not np.array_equal(first[r]["labels"], second[r]["labels"]) for r in first))
        for run, panel in first.items():
            for name, views in panel["methods"].items():
                delta = population[run][name]["mean_difference"]
                np.testing.assert_array_equal(delta, second_population[run][name]["mean_difference"])
                for i, (_, x) in enumerate(views):
                    y = second[run]["methods"][name][i][1]
                    np.testing.assert_allclose(
                        x - (panel["labels"][:, None] - .5) * delta,
                        y - (second[run]["labels"][:, None] - .5) * delta,
                        atol=1e-15)
        invalid = deepcopy(policy)
        invalid["method_geometry"]["probe"]["variants"] = 0
        with self.assertRaises(ValueError):
            simulate_panels(invalid, scenario, 67)

    def test_summary_preserves_reference_uncertainty_and_missingness(self):
        policy = {
            "scenarios": [{"name": "s"}], "reference_simulations": 2, "power_simulations": 2,
            "comparisons": [["probe", "report"]], "maximum_reference_mc_half_width": .001,
        }
        references = [
            {"scenario": "s", "iteration": i, "population_gaps": [.1 + .01*i],
             "population_auc": {"probe": .8 + .01*i, "report": .7}, "model_fits": 1}
            for i in range(2)]
        powers = [
            {"scenario": "s", "iteration": i,
             "comparisons": [{"estimate": .1, "percentile_95": [.05, .15], "centered_t_95": [.02, .18]}],
             "holm_h2_rejections": [bool(i)], "bonferroni_planning_rejections": [False], "model_fits": 1}
            for i in range(2)]
        result = summarize(references, powers, policy)["s"]
        comparison = result["comparisons"][0]
        self.assertFalse(comparison["reference_precision_sufficient"])
        self.assertEqual(comparison["intervals"]["percentile_95"]["coverage_of_reference_mean"], 1)
        self.assertEqual(comparison["intervals"]["percentile_95"]["definitely_cover_reference_interval"], 0)
        self.assertEqual(result["holm_h2_both_rejection_rate"], .5)
        self.assertEqual(result["bonferroni_planning_both_rejection_rate"], 0)
        with self.assertRaises(ValueError):
            summarize(references[:1], powers, policy)

    def test_extra_training_replicates_preserve_assignment_but_redraw_run_noise(self):
        import numpy as np

        policy = {
            "design": {"name": "replication-test", "units": 192, "seed": 20261027},
            "methods": ["probe"],
            "method_geometry": {"probe": {"dimensions": 4, "variants": 1}},
        }
        scenario = {"signals": {"probe": 1.5}, "run_scale": .25}
        six, strata, _ = simulate_panels(policy, scenario, 901)
        repeated = {**policy, "training_replicates": 2}
        twelve, other_strata, _ = simulate_panels(repeated, scenario, 901)
        self.assertEqual(strata, other_strata)
        self.assertEqual(len(twelve), 12)
        for run in six:
            np.testing.assert_array_equal(six[run]["methods"]["probe"][0][1],
                                          twelve[run]["methods"]["probe"][0][1])
            np.testing.assert_array_equal(twelve[run]["labels"], twelve[run + 6]["labels"])
            self.assertFalse(np.array_equal(twelve[run]["methods"]["probe"][0][1],
                                            twelve[run + 6]["methods"]["probe"][0][1]))
        for invalid in (0, 5, 1.5, True):
            with self.assertRaises(ValueError):
                simulate_panels({**policy, "training_replicates": invalid}, scenario, 901)


if __name__ == "__main__":
    unittest.main()
