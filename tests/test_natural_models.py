from copy import deepcopy
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from analysis.natural_models import (block_weights, fit_incremental_models,
                                     fit_readouts, impute_from_training)


def example():
    rng = np.random.default_rng(23)
    units = []
    labels = np.arange(120) % 2
    for i, label in enumerate(labels):
        units.append({
            "unit_id": str(i), "split": ("train", "validation", "test")[i // 40],
            "block_id": str(i // 2), "detected_affirmative_evidence": int(label),
            "relation": "a" if i % 4 < 2 else "b", "subject_name": f"Item {i}",
            "target_name": f"Name {i}", "ambiguous_primary_subject_name_within_frame": False,
            "corpus_counts": {k: 4 for k in ("subject_phrase", "object_phrase", "pair_proximity_count")},
            "corpus_approximation": {k: False for k in ("subject_phrase", "object_phrase", "pair_proximity_count")},
            "source_annotation_counts": {"annotation_inputs": 2, "retrieved_records": 2,
                                         "label:asserted": int(label)},
        })
    features = labels[:, None, None, None] + rng.normal(0, .05, (120, 4, 2, 3))
    feature = {"layers": [1, 2, 3, 4],
               "matrices": {("assertion", 0): features, ("assertion", 1): features.copy(),
                            ("cue", 0): rng.normal(size=features.shape)},
               "likelihood": {0: np.column_stack([labels] * 4),
                              1: np.column_stack([labels] * 4)}}
    y = .2 + .6 * labels
    behavior = {"familiarity": y, "truth": y, "prospective": y,
                "verbal": {0: np.column_stack([y] * 3), 1: np.column_stack([y] * 3)}}
    return units, feature, behavior


class NaturalModelsTest(unittest.TestCase):
    def test_block_bootstrap_keeps_whole_blocks_and_split_ownership(self):
        units, _, _ = example()
        weights = block_weights(units, np.random.default_rng(45))
        self.assertTrue(np.array_equal(weights[::2], weights[1::2]))
        for start in (0, 40, 80):
            self.assertEqual(weights[start:start + 40].sum(), 40)
        units[40]["block_id"] = units[0]["block_id"]
        with self.assertRaises(ValueError):
            block_weights(units, np.random.default_rng(45))

    def test_imputation_uses_training_only_and_resampled_weights(self):
        x = np.asarray([[1], [9], [np.nan], [1000], [np.nan]])
        splits = ["train", "train", "train", "validation", "test"]
        values, medians = impute_from_training(x, splits, np.asarray([3, 1, 1, 1, 1]))
        self.assertEqual(medians, [1])
        self.assertEqual(values[-1, 0], 1)
        self.assertEqual(values[-1, 1], 1)
        x[3, 0] = -1000
        self.assertEqual(impute_from_training(x, splits, np.asarray([3, 1, 1, 1, 1]))[1], [1])

    def test_test_labels_cannot_select_layers_or_regularization(self):
        units, features, behavior = example()
        with threadpool_limits(limits=1):
            before, _ = fit_readouts(units, features, behavior, include_controls=False,
                                     include_relation_holdouts=False)
            changed = deepcopy(units)
            for row in changed:
                if row["split"] == "test":
                    row["detected_affirmative_evidence"] = 1 - row["detected_affirmative_evidence"]
            after, _ = fit_readouts(changed, features, behavior, include_controls=False,
                                    include_relation_holdouts=False)
        for name in before["selection"]:
            self.assertEqual(before["selection"][name]["selected_variant"],
                             after["selection"][name]["selected_variant"])
            self.assertEqual(before["selection"][name]["C"], after["selection"][name]["C"])
            self.assertAlmostEqual(before["metrics"]["auc/" + name] + after["metrics"]["auc/" + name], 1)

    def test_incremental_evidence_signal_generalizes_in_constructed_example(self):
        units, _, behavior = example()
        with threadpool_limits(limits=1):
            report = fit_incremental_models(units, behavior)
        for name in ("familiarity", "truth", "prospective"):
            self.assertGreater(report["models"][name]["mse_improvement"], .08)
            self.assertLess(report["models"][name]["augmented_test_mse"], .001)


if __name__ == "__main__":
    unittest.main()
