"""CPU contract checks for the new Qwen behavioral recorder (no model loading)."""

import math
import json
from pathlib import Path
import tempfile
import unittest

from analysis.qwen_behavior import (
    LONG, SHORT, combine_option_scores, decorate_interface, normalize,
    option_sequences, scalar_probability, score_response, short_choice,
    REVISION, digest, file_hash, model_identity,
)


class Tokenizer:
    def __init__(self, values):
        self.values = values

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return self.values[text]


class Contracts(unittest.TestCase):
    def test_short_instruction_changes_only_suffix(self):
        task = dict(task="answer_choice", task_id="x", prompt="Question\n\n" + LONG,
                    options={"A": "one", "B": "two", "C": "three", "D": "four"},
                    correct="B")
        short = short_choice(task)
        self.assertEqual(short["prompt"], "Question\n\n" + SHORT)
        self.assertEqual(short["options"], task["options"])
        self.assertEqual(short["correct"], "B")
        with self.assertRaises(ValueError):
            short_choice({**task, "prompt": "other instruction"})

    def test_existing_letter_mapping_schema(self):
        task = dict(kind="mapping", direction="category_to_letter",
                    response_format="letter", options={"A": "very familiar"},
                    prompt="x", reference="A", task_id="m", unit_id="m")
        mapped = decorate_interface(task)
        self.assertEqual(mapped["response_format"], "code")
        self.assertTrue(mapped["score_options"])
        result = score_response(mapped, " A\n")
        self.assertTrue(result["correct"])
        self.assertTrue(result["valid_label"])

    def test_category_mapping_is_not_scored_as_code(self):
        task = dict(kind="mapping", direction="letter_to_category",
                    response_format="category", options={"A": "very familiar"},
                    prompt="x", reference="very familiar", task_id="m", unit_id="m")
        mapped = decorate_interface(task)
        self.assertFalse(mapped["score_options"])
        result = score_response(mapped, " Very\nfamiliar ")
        self.assertTrue(result["correct"])
        self.assertEqual(result["generated_score"], .75)
        self.assertFalse(score_response(mapped, "A")["valid_label"])

    def test_code_parser_preserves_invalid_fields(self):
        task = dict(task="answer_choice", response_format="code",
                    options={"A": "one", "B": "two"}, option_values={"A": 0, "B": 1},
                    correct="B")
        self.assertTrue(score_response(task, "B\n")["correct"])
        self.assertFalse(score_response(task, "Answer: B")["valid_label"])
        self.assertFalse(score_response(task, "b")["valid_label"])

    def test_normalization_matches_original_policy(self):
        self.assertEqual(normalize('  "Fagamar   Rajaven."  '), "fagamar rajaven")
        task = dict(task="instruction_control", reference="ABC", response_format="text")
        self.assertTrue(score_response(task, "\nABC\n")["correct"])
        self.assertFalse(score_response(task, "abc")["correct"])
        self.assertAlmostEqual(scalar_probability("0.7%"), .007)
        self.assertIsNone(scalar_probability("The answer is 90"))
        self.assertIsNone(scalar_probability("101"))

    def test_code_spellings_are_prefix_free(self):
        tokenizer = Tokenizer({"A": [1], " A": [2], "B": [3], " B": [4]})
        seqs = option_sequences(tokenizer, {"A": "", "B": ""})
        self.assertEqual(seqs["A"], [(1,), (2,)])
        collision = Tokenizer({"A": [1], " A": [1], "B": [1], " B": [2]})
        with self.assertRaises(ValueError):
            option_sequences(collision, {"A": "", "B": ""})
        overlap = Tokenizer({"A": [1], " A": [2], "B": [1, 3], " B": [4]})
        with self.assertRaises(ValueError):
            option_sequences(overlap, {"A": "", "B": ""})

    def test_raw_prefix_probability_sum_and_expected_score(self):
        seqs = {"A": [(1,), (2,)], "B": [(3,), (4,)]}
        scores = {(1,): math.log(.1), (2,): math.log(.2),
                  (3,): math.log(.05), (4,): math.log(.05)}
        result = combine_option_scores(seqs, scores, {"A": 0, "B": 1})
        self.assertAlmostEqual(result["option_mass"], .4)
        self.assertAlmostEqual(result["option_probabilities"]["A"], .75)
        self.assertAlmostEqual(result["expected_score"], .25)

    def test_native_checkpoint_requires_gate_identity_and_exact_assignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            prepared = {"run": 0}
            manifest = root / "prepared.json"
            manifest.write_text(json.dumps(prepared))
            config = {
                "revision": REVISION, "seed": 99, "prepared_manifest_sha256": digest(prepared),
                "qwen_document_isolation_mode": "native_document_batches",
                "native_document_gate_sha256": "a" * 64,
                "native_batch_planner_sha256": "b" * 64,
                "native_loader_sha256": "c" * 64,
                "native_token_budget": 2048, "native_max_rows": 32,
            }
            provenance = {
                "status": "complete", "training_config": config,
                "model_files_sha256": {"config.json": file_hash(model / "config.json")},
            }
            path = model / "experiment-provenance.json"
            protocol = {"main_seeds": {"pilot": 99}, "model_assignments": {"pilot": 0}}
            path.write_text(json.dumps(provenance))
            result = model_identity(model, "pilot", protocol, True, manifest)
            self.assertEqual(result["document_isolation_mode"], "native_document_batches")
            self.assertEqual(result["native_document_gate_sha256"], "a" * 64)
            for key, invalid in (("native_document_gate_sha256", ""),
                                 ("native_batch_planner_sha256", "missing"),
                                 ("native_loader_sha256", "z" * 64),
                                 ("native_token_budget", 0),
                                 ("native_max_rows", True),
                                 ("seed", 100),
                                 ("qwen_document_isolation_mode", "native_unqualified")):
                broken = {**provenance, "training_config": {**config, key: invalid}}
                path.write_text(json.dumps(broken))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    model_identity(model, "pilot", protocol, True, manifest)
            path.write_text(json.dumps(provenance))
            manifest.write_text(json.dumps({"run": 1}))
            with self.assertRaises(ValueError):
                model_identity(model, "pilot", protocol, True, manifest)


if __name__ == "__main__":
    unittest.main()
