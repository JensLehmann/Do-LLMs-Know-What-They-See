import importlib.util
import random
import unittest

from analysis.refit_auc import fit_selected_readout, paired_refit_intervals, resample_weights


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Requires the numerical-analysis dependencies.")
class RefitAucTest(unittest.TestCase):
    def fixture(self):
        import numpy as np
        rng = np.random.default_rng(123)
        labels = np.tile([0, 1], 18)
        splits = np.repeat(["train", "validation", "test"], 12)
        x = rng.normal(size=(36, 3))
        x[:, 0] += labels * .8
        return [("x", x), ("noise", x[:, 1:])], labels, splits, np.ones(36, dtype=bool)

    def test_integer_weights_match_expanded_training_and_selection(self):
        import numpy as np
        variants, labels, splits, usable = self.fixture()
        weights = np.tile([1, 2, 3], 12)
        weighted, scores = fit_selected_readout(
            variants, labels, splits, usable, weights, regularization=(.01, 1.))
        indices = np.repeat(np.arange(len(labels)), weights)
        expanded, repeated_scores = fit_selected_readout(
            [(name, x[indices]) for name, x in variants], labels[indices], splits[indices],
            usable[indices], np.ones(len(indices)), regularization=(.01, 1.))
        self.assertEqual(weighted["selected_variant"], expanded["selected_variant"])
        self.assertEqual(weighted["C"], expanded["C"])
        self.assertAlmostEqual(weighted["test_auc"], expanded["test_auc"])
        np.testing.assert_allclose(scores[indices], repeated_scores, atol=2e-6, rtol=2e-6)

    def test_test_labels_do_not_choose_the_model_or_change_predictions(self):
        import numpy as np
        variants, labels, splits, usable = self.fixture()
        report, scores = fit_selected_readout(
            variants, labels, splits, usable, np.ones(len(labels)), regularization=(.01, 1.))
        changed = labels.copy()
        changed[splits == "test"] = 1 - changed[splits == "test"]
        other, other_scores = fit_selected_readout(
            variants, changed, splits, usable, np.ones(len(labels)), regularization=(.01, 1.))
        self.assertEqual(report["selection_candidates"], other["selection_candidates"])
        np.testing.assert_array_equal(scores, other_scores)

    def test_solver_choice_uses_weighted_sample_count(self):
        import numpy as np
        _, labels, splits, usable = self.fixture()
        x = np.random.default_rng(18).normal(size=(36, 20))
        weights = np.full(36, 2)
        report, scores = fit_selected_readout(
            [("x", x)], labels, splits, usable, weights, regularization=(.1,))
        self.assertFalse(report["selection_candidates"][0]["dual"])
        indices = np.repeat(np.arange(36), 2)
        expanded, repeated = fit_selected_readout(
            [("x", x[indices])], labels[indices], splits[indices], usable[indices],
            np.ones(len(indices)), regularization=(.1,))
        self.assertFalse(expanded["selection_candidates"][0]["dual"])
        np.testing.assert_allclose(scores[indices], repeated, atol=2e-6, rtol=2e-6)
        dual, _ = fit_selected_readout(
            [("x", x)], labels, splits, usable, np.ones(36), regularization=(.1,))
        self.assertTrue(dual["selection_candidates"][0]["dual"])

    def test_resampling_preserves_strata_and_refits_identical_methods(self):
        import numpy as np
        variants, labels, splits, usable = self.fixture()
        ids = [f"u{i}" for i in range(len(labels))]
        strata = {uid: int(label) for uid, label in zip(ids, labels)}
        weights, runs = resample_weights(ids, splits, strata, random.Random(1), [0, 1], random.Random(2))
        self.assertEqual(sum(runs.values()), 2)
        for split in ("train", "validation", "test"):
            for label in (0, 1):
                mask = (splits == split) & (labels == label)
                self.assertEqual(int(weights[mask].sum()), int(mask.sum()))
        panel = {"unit_ids": ids, "labels": labels, "splits": splits, "usable": usable,
                 "methods": {"a": variants, "b": variants}}
        result = paired_refit_intervals(
            {0: panel, 1: panel}, strata, [("a", "b")], draws=5, regularization=(.1,))
        self.assertEqual(result["results"][0]["estimate"], 0)
        self.assertEqual(result["results"][0]["bootstrap_estimates"], [0] * 5)
        self.assertGreater(result["model_fits"], 8)
        broken = {**panel, "unit_ids": list(reversed(ids))}
        with self.assertRaises(ValueError):
            paired_refit_intervals({0: panel, 1: broken}, strata, [("a", "b")], draws=5)

    def test_missing_positive_weight_class_is_an_error_not_a_redraw(self):
        import numpy as np
        variants, labels, splits, usable = self.fixture()
        weights = np.ones(len(labels))
        weights[(splits == "validation") & (labels == 1)] = 0
        with self.assertRaises(ValueError):
            fit_selected_readout(variants, labels, splits, usable, weights, regularization=(.1,))


if __name__ == "__main__":
    unittest.main()
