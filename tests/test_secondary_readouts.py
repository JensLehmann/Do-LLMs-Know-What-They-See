import unittest

from analysis.main_inference import analysis_seed
from analysis.main_observations import predictive_panel
from analysis.refit_auc import fit_selected_readout
from analysis.secondary_readouts import run_controls, training_subset_weights
from exposurelab.design import Design, generate_units
from exposurelab.prompts import unit_tasks
from tests.test_main_observations import prediction


class SecondaryReadoutTests(unittest.TestCase):
    def test_main_training_subsets_are_nested_and_leave_validation_test_untouched(self):
        import numpy as np
        units = generate_units(Design("confirmatory", 3072, 20261027))
        small, medium, full = [training_subset_weights(units, fraction) for fraction in (.25, .5, 1.)]
        train = np.asarray([unit.split == "train" for unit in units])
        self.assertEqual([int(values[train].sum()) for values in (small, medium, full)], [192, 384, 768])
        self.assertTrue(np.all(small <= medium) and np.all(medium <= full))
        self.assertTrue(np.all(small[~train] == 1) and np.all(medium[~train] == 1))
        with self.assertRaises(ValueError):
            training_subset_weights(units, .1)

    def test_full_control_panel_preserves_primary_fit_and_excludes_heldout_relations(self):
        import numpy as np
        design = Design("pilot", 192, 20261025)
        units = generate_units(design)
        tasks = [task for unit in units for task in unit_tasks(unit, design.seed)]
        predictions = [prediction(task) for task in tasks]
        likelihoods = [
            {"unit_id": unit.unit_id, "family": family, "template": template, "is_target": True,
             "log_probability": -float(template + 1), "mean_log_probability": -.1}
            for unit in units for family, templates in (
                ("heldout_assertion", (0, 1)), ("answer_likelihood", (0,))) for template in templates
        ]
        rng = np.random.default_rng(17)
        assertions = {i: rng.normal(size=(192, 4, 2, 3)).astype(np.float32) for i in (0, 1)}
        original = {i: rng.normal(size=(192, 4, 2, 3)).astype(np.float32) for i in (0, 1)}
        cues = {0: rng.normal(size=(192, 4, 2, 3)).astype(np.float32)}
        primary, transfer = predictive_panel(
            design, units, 0, predictions, likelihoods, assertions, [8, 16, 24, 32])
        result, scores, transferred = run_controls(
            design, units, 0, primary, transfer, assertions, cues, original, [8, 16, 24, 32])
        self.assertEqual(len(result["families"]), 10)
        self.assertEqual(result["model_fits"], 390)
        self.assertEqual(set(scores), set(transferred))
        reference, _ = fit_selected_readout(
            primary["methods"]["assertion_probe"], primary["labels"], primary["splits"],
            primary["usable"], np.ones(192), seed=analysis_seed("h2_primary_refit"))
        observed = result["families"]["assertion_probe"]
        for key in ("selected_variant", "C", "test_auc", "selection_candidates"):
            self.assertEqual(observed[key], reference[key])
        self.assertEqual(result["families"]["original_checkpoint_probe"]["fit_seed"],
                         analysis_seed("original_checkpoint_controls"))
        self.assertIsNone(result["families"]["entity_cue_probe"]["wording_transfer_test_auc"])
        self.assertEqual(len(result["relation_holdouts"]), 8)
        for value in result["relation_holdouts"].values():
            self.assertEqual(value["heldout_test_units"], 8)
            self.assertEqual(value["selection"]["split_weight"]["train"], 28)
            self.assertEqual(value["selection"]["split_weight"]["validation"], 28)
        self.assertEqual(set(result["training_size_sensitivity"]), {"0.25", "0.5", "1.0"})


if __name__ == "__main__":
    unittest.main()
