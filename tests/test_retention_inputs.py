from copy import deepcopy
from unittest.mock import patch
import unittest

from analysis.retention_inputs import load_retention_scores
from analysis.retention_intervals import MODELS


class RetentionInputTests(unittest.TestCase):
    def setUp(self):
        self.values = {
            name: {
                "unit_ids": [1, 2], "instruction_counts": [1, 2],
                "official_scorer": {"seed": 0}, "generation_contract": {"cap": 2048},
                "panel": {"strict_prompt": [True, False]},
                "binding": {"model": {"experiment_provenance_sha256": name}},
            }
            for name in MODELS
        }

    def load(self, names=MODELS):
        with patch("analysis.retention_inputs.load_retention_checkpoint_scores",
                   side_effect=lambda benchmark, path, sha, name, spec, **kw: self.values[name]):
            return load_retention_scores(
                "ifeval", "unused", "input", {name: {} for name in names},
                protocol_sha256="protocol", original_model={}, scorer_adapter_sha256="scorer")

    def test_full_distinct_model_frame_is_required(self):
        self.assertEqual(set(self.load()["panels"]), set(MODELS))
        with self.assertRaisesRegex(ValueError, "eight-model"):
            self.load(MODELS[:-1])
        self.values["run-05"]["binding"] = deepcopy(self.values["run-04"]["binding"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.load()

    def test_cross_model_generation_scoring_and_prompt_alignment_must_match(self):
        for key, changed in (
            ("official_scorer", {"seed": 1}),
            ("generation_contract", {"cap": 1024}),
            ("unit_ids", [2, 1]),
            ("instruction_counts", [2, 1]),
        ):
            with self.subTest(key=key):
                saved = self.values["run-02"][key]
                self.values["run-02"][key] = changed
                with self.assertRaisesRegex(ValueError, "differs across"):
                    self.load()
                self.values["run-02"][key] = saved


if __name__ == "__main__":
    unittest.main()
