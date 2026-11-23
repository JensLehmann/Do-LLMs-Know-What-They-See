"""Focused statistical and artifact-contract checks for the added comparisons."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from analysis.review_natural_baselines import (
    FAMILY_SIZE, INCREMENTS, METHODS, evaluation_masks, feature_variants,
    fit_panel, relation_scores, summarize_metric, tabular_features,
)
from analysis.review_natural_prepare import portable_units
from analysis.review_natural_run import collect, run
from exposurelab.io import atomic_json, file_digest, write_jsonl


def example():
    rng = np.random.default_rng(29)
    units = []
    for index in range(72):
        label = index % 2
        units.append({
            "unit_id": str(index), "block_id": str(index // 2),
            "split": ("train", "validation", "test")[index // 24],
            "relation": "a" if index % 4 < 2 else "b",
            "subject_name": f"Entity {index}", "target_name": f"Target {index}",
            "ambiguous_primary_subject_name_within_frame": False,
            "detected_affirmative_evidence": label,
            "corpus_counts": {"subject_phrase": 3, "object_phrase": index % 3,
                              "pair_proximity_count": 1},
            "source_annotation_counts": {"annotation_inputs": 1, "retrieved_records": 2,
                                         "label:asserted": label},
        })
    labels = np.asarray([u["detected_affirmative_evidence"] for u in units])
    return units, {
        "layers": [1, 2, 3, 4],
        "cue": rng.normal(size=(72, 4, 3)),
        "assertion": labels[:, None, None] + rng.normal(0, .1, size=(72, 4, 3)),
    }


class ReviewNaturalBaselinesTest(unittest.TestCase):
    def test_relation_prevalence_uses_only_weighted_fitting_and_fallback(self):
        units, _ = example()
        weights = np.ones(len(units))
        weights[0] = 4
        before, report = relation_scores(units, weights)
        changed = deepcopy(units)
        for u in changed:
            if u["split"] != "train":
                u["detected_affirmative_evidence"] = 1 - u["detected_affirmative_evidence"]
        after, _ = relation_scores(changed, weights)
        np.testing.assert_array_equal(before, after)
        self.assertAlmostEqual(report["rates"]["a"], 6 / 15)
        for index, u in enumerate(units):
            if u["split"] == "train" and u["relation"] == "a":
                weights[index] = 0
        _, report = relation_scores(units, weights)
        self.assertEqual(report["fallback_relations"], ["a"])
        self.assertEqual(report["rates"]["a"], report["global_fitting_fraction"])

    def test_target_annotation_counts_cannot_enter_nuisance_features(self):
        units, feature = example()
        before, _ = tabular_features(units, np.ones(len(units)))
        altered = deepcopy(units)
        for u in altered:
            u["source_annotation_counts"]["label:asserted"] = 100000
            u["source_annotation_counts"]["route:adjudicated"] = 999
        after, _ = tabular_features(altered, np.ones(len(units)))
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        for method in METHODS[3:]:
            variants = feature_variants(method, before, feature)
            self.assertEqual(len(variants), 4)
            for index, (_, values) in enumerate(variants):
                if method.endswith("_assertion"):
                    np.testing.assert_allclose(values[:, -3:], feature["assertion"][:, index],
                                               rtol=1e-6)

    def test_test_labels_cannot_select_and_all_methods_share_masks(self):
        units, feature = example()
        changed = deepcopy(units)
        for u in changed:
            if u["split"] == "test":
                u["detected_affirmative_evidence"] = 1 - u["detected_affirmative_evidence"]
        with threadpool_limits(limits=1):
            before = fit_panel(units, feature, include_scores=True)
            after = fit_panel(changed, feature, include_scores=True)
        self.assertFalse(before["failures"])
        self.assertEqual(before["model_fit_candidates"], 108)
        for method in METHODS:
            np.testing.assert_array_equal(before["scores"][method], after["scores"][method])
            if method != "relation_only":
                for key in ("C", "selected_variant", "validation_auc"):
                    self.assertEqual(before["selection"][method][key], after["selection"][method][key])
            a = before["metrics"]["full_test/auc/" + method]
            b = after["metrics"]["full_test/auc/" + method]
            self.assertAlmostEqual(a + b, 1)
        self.assertEqual(len(before["scores"]), 7)
        for name, (left, right) in INCREMENTS.items():
            self.assertAlmostEqual(before["metrics"]["full_test/increment/" + name],
                                   before["metrics"]["full_test/auc/" + left]
                                   - before["metrics"]["full_test/auc/" + right])

    def test_observed_context_and_sparse_relations_remain_explicit(self):
        units, feature = example()
        for u in units:
            u["source_annotation_counts"]["annotation_inputs"] = u["detected_affirmative_evidence"]
        with threadpool_limits(limits=1):
            report = fit_panel(units, feature)
        self.assertEqual(report["estimability"]["observed_context_test"]["positive_candidates"], 12)
        self.assertEqual(report["estimability"]["observed_context_test"]["negative_candidates"], 0)
        self.assertIsNone(report["metrics"]["observed_context_test/auc/relation_only"])
        self.assertIsNone(report["metrics"]["observed_context_test/increment/assertion_increment"])
        self.assertIsNotNone(report["metrics"]["full_test/auc/relation_only"])

    def test_missing_draw_or_failed_method_is_never_discarded(self):
        self.assertEqual(FAMILY_SIZE, 16)
        result = summarize_metric(.1, [.1, None, .2], primary=True)
        self.assertEqual(result["undefined_draws"], 1)
        self.assertIsNone(result["normal_95"])
        self.assertIsNone(result["bonferroni_normal_95"])
        result = summarize_metric(.1, [.1, .05, .15], primary=True)
        self.assertLess(result["bonferroni_normal_95"][0], result["normal_95"][0])
        units, feature = example()
        with patch("analysis.review_natural_baselines.fit_selected_readout",
                   side_effect=ValueError("intentional fit failure")):
            report = fit_panel(units, feature)
        self.assertEqual(len(report["failures"]), 6)
        self.assertIsNotNone(report["metrics"]["full_test/auc/relation_only"])
        self.assertIsNone(report["metrics"]["full_test/increment/assertion_increment"])

    def test_portable_fields_preserve_numerical_design_without_names(self):
        units, _ = example()
        portable = portable_units(units)
        self.assertNotIn("subject_name", portable[0])
        self.assertNotIn("label:asserted", portable[0]["source_annotation_counts"])
        self.assertEqual(portable[0]["subject_name_length"], len(units[0]["subject_name"]))
        original, _ = tabular_features(units, np.ones(len(units)))
        exported, _ = tabular_features(portable, np.ones(len(units)))
        for key in original:
            np.testing.assert_array_equal(original[key], exported[key])
        for key in evaluation_masks(units):
            np.testing.assert_array_equal(evaluation_masks(units)[key], evaluation_masks(portable)[key])

    def test_portable_point_and_draw_phases_collect_without_dropping_missing_draws(self):
        units, features = example()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs, frozen = root / "inputs", root / "frozen"
            inputs.mkdir()
            frozen.mkdir()
            (frozen / "PROTOCOL.md").write_text("Synthetic protocol for runner contract test.\n")
            atomic_json(frozen / "freeze.json", {
                "draws": 1000, "seed": 2026102817,
                "panels": ["base", "rlvr", "olmoe", "pythia"],
                "protocol_sha256": file_digest(frozen / "PROTOCOL.md"),
                "primary_contrasts": [[m, s, c]
                                     for m in ("base", "rlvr", "olmoe", "pythia")
                                     for s in ("full_test", "observed_context_test")
                                     for c in INCREMENTS],
            })
            models = {}
            for model in ("base", "rlvr", "olmoe", "pythia"):
                filename = model + "-units.jsonl"
                write_jsonl(inputs / filename, portable_units(units))
                models[model] = {"units": filename, "layers": features["layers"]}
                for name in ("cue", "assertion"):
                    filename = model + "-" + name + ".npy"
                    np.save(inputs / filename, features[name].astype(np.float16))
                    models[model][name] = filename
            atomic_json(inputs / "manifest.json", {
                "schema": "review_natural_numeric_cache_v1",
                "models": models,
                "freeze_sha256": file_digest(frozen / "freeze.json"),
                "protocol_sha256": file_digest(frozen / "PROTOCOL.md"),
                "files_sha256": {p.name: file_digest(p) for p in inputs.iterdir()},
            })
            phase = root / "phase"
            run(SimpleNamespace(
                inputs=inputs, freeze_dir=frozen, output=phase, models=["base"],
                phase="both", draw_start=0, draw_count=2, workers=1, maximum_seconds=30))
            report = collect(SimpleNamespace(inputs=inputs, freeze_dir=frozen,
                                             runs=[phase], output=root / "collected"))
            self.assertEqual(report["status"], "incomplete_required_points_or_draws_preserved")
            self.assertEqual(len(report["missing_draws"]["base"]), 998)
            result = report["results"]["base/full_test/increment/assertion_increment"]
            self.assertEqual(result["defined_draws"], 2)
            self.assertEqual(result["undefined_draws"], 998)
            self.assertIsNone(result["normal_95"])
            self.assertIsNone(result["bonferroni_normal_95"])


if __name__ == "__main__":
    unittest.main()
