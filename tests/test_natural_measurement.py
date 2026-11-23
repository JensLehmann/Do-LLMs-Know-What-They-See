from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from exposurelab.io import file_digest
from natural.measurement import (REQUIRED_SOURCES, cached_model, model_record,
                                 parse_generation, validate_policy, validate_tasks)


class TokenizerStub:
    def __init__(self, text):
        self.text = text

    def decode(self, tokens, skip_special_tokens):
        return self.text


def task():
    return {"task_id": "control:1", "unit_id": "control:1", "task": "frequency_control",
            "prompt": "Which item?", "options": {"A": "one", "B": "two"},
            "option_values": {"A": 1., "B": 0.}}


class NaturalMeasurementTest(unittest.TestCase):
    def test_exact_field_and_token_censoring_remain_separate(self):
        row = parse_generation(TokenizerStub(" A\nQuestion:"), [10, 11], {"A": "one"}, 8, [0])
        self.assertEqual(row["response"], "A")
        self.assertEqual(row["raw_decoded_response"], " A\nQuestion:")
        self.assertEqual(row["stop_reason"], "first_newline")
        self.assertTrue(row["valid_label"])
        self.assertIsNone(row["correct"])
        bad = parse_generation(TokenizerStub("A: one\n"), [10, 11], {"A": "one"}, 8, [0])
        self.assertFalse(bad["valid_label"])
        capped = parse_generation(TokenizerStub("Some unfinished name"), [3] * 48, {}, 48, [0])
        self.assertTrue(capped["field_censored_by_token_limit"])
        self.assertIsNone(capped["valid_label"])
        self.assertIsNone(capped["correct"])

    def test_empty_field_eos_and_last_token_newline(self):
        row = parse_generation(TokenizerStub("\nA"), [2], {"A": "one"}, 8, [0])
        self.assertEqual(row["response"], "")
        self.assertFalse(row["valid_label"])
        eos = parse_generation(TokenizerStub("A"), [2, 0], {"A": "one"}, 8, [0])
        self.assertEqual(eos["stop_reason"], "eos")
        last = parse_generation(TokenizerStub("A\n"), [2] * 8, {"A": "one"}, 8, [0])
        self.assertTrue(last["reached_token_limit"])
        self.assertFalse(last["field_censored_by_token_limit"])
        with self.assertRaises(ValueError):
            parse_generation(TokenizerStub("A"), [2], {"A": "one"}, 8, [0])

    def test_main_units_cannot_use_development_scope(self):
        row = task()
        row["unit_id"] = "natural:P19:Q1:Q2"
        with self.assertRaises(ValueError):
            validate_tasks([row], "development")
        validate_tasks([row], "natural")
        with self.assertRaises(ValueError):
            validate_tasks([task(), task()], "development")
        row = task()
        row["option_values"] = {"A": .5}
        with self.assertRaises(ValueError):
            validate_tasks([row], "development")

    def test_policy_rejects_source_and_cohort_mismatches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = {}
            for relative in REQUIRED_SOURCES:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# fixed source\n")
                sources[relative] = file_digest(path)
            tasks_file = root / "tasks.jsonl"
            tasks_file.write_text(json.dumps(task()) + "\n")
            policy = {
                "scope": "development", "status": "frozen_development_measurement",
                "prompt_mode": "completion", "response_termination": "first_newline",
                "option_surface_policy": "bare_or_space", "option_token_limit": 8,
                "free_token_limit": 48, "weight_loading_dtype": "bfloat16",
                "computation_dtype": "bfloat16", "allow_tf32": False,
                "source_files_sha256": sources,
                "tasks": {"path": str(tasks_file), "sha256": file_digest(tasks_file), "count": 1},
            }
            self.assertEqual(validate_policy(policy, root), [task()])
            native = deepcopy(policy)
            native["prompt_mode"] = "chat"
            with self.assertRaises(ValueError):
                validate_policy(native, root)
            native["measurement_variant"] = "native_chat_robustness"
            self.assertEqual(validate_policy(native, root), [task()])
            wrong = deepcopy(policy)
            wrong["computation_dtype"] = "float32"
            with self.assertRaises(ValueError):
                validate_policy(wrong, root)
            source = root / "natural/measurement.py"
            source.write_text("# changed\n")
            with self.assertRaises(ValueError):
                validate_policy(policy, root)
            source.write_text("# fixed source\n")
            row = task()
            row["unit_id"] = "natural:P19:Q1:Q2"
            tasks_file.write_text(json.dumps(row) + "\n")
            policy["tasks"]["sha256"] = file_digest(tasks_file)
            policy.update(scope="natural", status="frozen_natural_measurement")
            cohort = root / "cohort.json"
            cohort.write_text(json.dumps({"status": "frozen_natural_cohort",
                                         "unit_ids": ["natural:wrong"]}))
            protocol = root / "protocol.json"
            protocol.write_text(json.dumps({
                "status": "frozen_natural_measurement_protocol",
                "tasks_sha256": file_digest(tasks_file), "cohort_sha256": file_digest(cohort)}))
            policy["cohort"] = {"path": str(cohort), "sha256": file_digest(cohort)}
            policy["protocol"] = {"path": str(protocol), "sha256": file_digest(protocol)}
            with self.assertRaises(ValueError):
                validate_policy(policy, root)

    def test_pinned_pytorch_weights_are_supported_and_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = root / "snapshot"
            snapshot.mkdir()
            (snapshot / "config.json").write_text("{}")
            (snapshot / "pytorch_model.bin").write_bytes(b"test-only, not actual weights")
            record = {
                "status": "downloaded_and_hash_verified_no_inference",
                "stage": "sft", "repository": "example/model", "revision": "a" * 40,
                "panel_sha256": "b" * 64, "weight_format": "pytorch_weights_only_required",
                "snapshot": str(snapshot),
                "metadata_sha256": {"config.json": file_digest(snapshot / "config.json")},
                "weights_sha256": {"pytorch_model.bin": file_digest(snapshot / "pytorch_model.bin")},
            }
            file = root / "complete.json"
            file.write_text(json.dumps(record))
            policy = {"models": [{
                "stage": "sft", "repository": "example/model", "revision": "a" * 40,
                "panel_sha256": "b" * 64,
                "loader_files_sha256": record["metadata_sha256"],
                "download_record": {"path": str(file), "sha256": file_digest(file)}}]}
            self.assertEqual(cached_model(policy, "sft")[1], record)
            with self.assertRaises(ValueError):
                model_record(policy, "base")
            (snapshot / "generation_config.json").write_text("{}")
            with self.assertRaises(ValueError):
                cached_model(policy, "sft")
            (snapshot / "generation_config.json").unlink()
            # Cross-family download records also bind a model card. It is
            # allowed as metadata and remains subject to byte verification.
            (snapshot / "README.md").write_text("Pinned model card")
            record["metadata_sha256"]["README.md"] = file_digest(snapshot / "README.md")
            file.write_text(json.dumps(record))
            policy["models"][0]["download_record"]["sha256"] = file_digest(file)
            self.assertEqual(cached_model(policy, "sft")[1], record)
            (snapshot / "README.md").write_text("Changed card")
            with self.assertRaises(ValueError):
                cached_model(policy, "sft")
            (snapshot / "README.md").write_text("Pinned model card")
            (snapshot / "pytorch_model.bin").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                cached_model(policy, "sft")


if __name__ == "__main__":
    unittest.main()
