from collections import defaultdict
import unittest

from analysis.auc_intervals import weighted_auc
from analysis.main_observations import predictive_panel
from analysis.secondary_readouts import run_controls
from analysis.secondary_refit_controls import refit_controls
from exposurelab.design import Design, generate_units
from exposurelab.prompts import unit_tasks
from tests.test_main_observations import prediction


def fixture():
    import numpy as np

    design = Design("method-test", 192, 20261025)
    units = generate_units(design)
    tasks = [task for unit in units for task in unit_tasks(unit, design.seed)]
    predictions = [prediction(task) for task in tasks]
    likelihoods = [
        {"unit_id": unit.unit_id, "family": family, "template": template, "is_target": True,
         "log_probability": -float(template + 1), "mean_log_probability": -.1}
        for unit in units for family, templates in (
            ("heldout_assertion", (0, 1)), ("answer_likelihood", (0,)))
        for template in templates]
    rng = np.random.default_rng(17)
    assertions = {i: rng.normal(size=(192, 4, 2, 3)).astype(np.float32) for i in (0, 1)}
    original = {i: rng.normal(size=(192, 4, 2, 3)).astype(np.float32) for i in (0, 1)}
    cues = {0: rng.normal(size=(192, 4, 2, 3)).astype(np.float32)}
    primary, transfer = predictive_panel(
        design, units, 0, predictions, likelihoods, assertions, [8, 16, 24, 32])
    return design, units, 0, primary, transfer, assertions, cues, original, [8, 16, 24, 32]


class SecondaryRefitControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arguments = fixture()

    def test_unit_weight_one_reproduces_every_frozen_point_fit_and_score(self):
        import numpy as np

        expected, expected_scores, expected_transfer = run_controls(*self.arguments)
        actual, scores, transfer = refit_controls(*self.arguments, unit_weights=np.ones(192))
        for key in ("families", "relation_holdouts", "training_size_sensitivity",
                    "model_fits", "fit_seed", "readout_source_sha256"):
            self.assertEqual(actual[key], expected[key])
        for method in expected_scores:
            np.testing.assert_array_equal(scores[method], expected_scores[method])
            np.testing.assert_array_equal(transfer[method], expected_transfer[method])

    def test_test_weights_are_used_for_transfer_and_entity_subgroup_aucs(self):
        import numpy as np

        weights = np.ones(192)
        groups = defaultdict(list)
        units, primary = self.arguments[1], self.arguments[3]
        for index, unit in enumerate(units):
            if unit.split == "test":
                groups[unit.relation, unit.base_cell].append(index)
        for members in groups.values():
            weights[members[0]], weights[members[1]] = .5, 1.5
        report, scores, transfer = refit_controls(*self.arguments, unit_weights=weights)
        test = (primary["splits"] == "test") & primary["usable"]
        expected = weighted_auc(primary["labels"][test].tolist(),
                                transfer["assertion_probe"][test].tolist(), weights[test].tolist())
        self.assertEqual(report["families"]["assertion_probe"]["wording_transfer_test_auc"], expected)
        # Training and validation weights remain one, so the fitted model must
        # reproduce the independent point fit even when evaluation weights differ.
        reference, reference_scores, _ = run_controls(*self.arguments)
        np.testing.assert_array_equal(scores["assertion_probe"], reference_scores["assertion_probe"])
        self.assertEqual(report["families"]["assertion_probe"]["selection_candidates"],
                         reference["families"]["assertion_probe"]["selection_candidates"])
        from exposurelab.design import assigned_cell
        cells = [assigned_cell(self.arguments[0], unit, 0) for unit in units]
        for entity in (64, 256):
            mask = test & np.asarray([cell[0] == entity for cell in cells])
            expected = weighted_auc(primary["labels"][mask].tolist(),
                                    scores["assertion_probe"][mask].tolist(), weights[mask].tolist())
            self.assertEqual(report["families"]["assertion_probe"]["by_entity_dose"][str(entity)],
                             expected)

    def test_invalid_or_missing_unit_weights_are_rejected(self):
        import numpy as np

        for weights in (np.ones(191), np.full(192, -1.), np.full(192, np.nan)):
            with self.assertRaises(ValueError):
                refit_controls(*self.arguments, unit_weights=weights)


if __name__ == "__main__":
    unittest.main()
