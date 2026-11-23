from dataclasses import asdict
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from analysis.checkpoint_diagnostics import encode_task, score_batch
from analysis.likelihood_tasks import diagnostic_tasks
from analysis.measurement_export import (
    export_measurements, extraction_binding, prepare_computation, validate_inputs,
)
from exposurelab.design import Design, design_manifest, generate_units
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl


def prepare_fixture(root, name="confirmatory"):
    design = Design(name, 192, 42)
    units = generate_units(design)
    folder, tasks = root / "design", root / "likelihood" / "tasks.jsonl"
    atomic_json(folder / "manifest.json", design_manifest(design, units))
    write_jsonl(folder / "units.jsonl", (asdict(unit) for unit in units))
    rows = list(diagnostic_tasks(units))
    write_jsonl(tasks, rows)
    atomic_json(tasks.parent / "manifest.json", {
        "tasks": len(rows), "tasks_sha256": file_digest(tasks),
        "design_sha256": file_digest(folder / "manifest.json"),
    })
    return folder, tasks, design, units, rows


class MeasurementInputTests(unittest.TestCase):
    def test_main_requires_exact_binding_even_with_generic_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder, tasks, *_ = prepare_fixture(root)
            with self.assertRaises(ValueError):
                validate_inputs(folder, tasks, 0, None)
            protocol = root / "protocol.json"
            record = {"status": "frozen", "pilot_report_sha256": "a" * 64,
                      "primary_analysis": {"fixture": True}, "exclusions": ["fixture"]}
            atomic_json(protocol, record)
            with self.assertRaisesRegex(ValueError, "bind these exact"):
                validate_inputs(folder, tasks, 0, protocol)
            record["likelihood_extraction"] = extraction_binding(folder, tasks)
            atomic_json(protocol, record)
            self.assertEqual(validate_inputs(folder, tasks, 0, protocol)[0].name, "confirmatory")
            record["likelihood_extraction"]["positions"] = [-1]
            atomic_json(protocol, record)
            with self.assertRaisesRegex(ValueError, "bind these exact"):
                validate_inputs(folder, tasks, 0, protocol)

    def test_altered_wording_fails_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            folder, tasks, _, _, rows = prepare_fixture(Path(temp), "pilot")
            rows[0]["text"] += " altered"
            write_jsonl(tasks, rows)
            record = read_json(tasks.parent / "manifest.json")
            record["tasks_sha256"] = file_digest(tasks)
            atomic_json(tasks.parent / "manifest.json", record)
            with self.assertRaisesRegex(ValueError, "reproduce from the design"):
                validate_inputs(folder, tasks, 0, None)

    def test_pilot_input_and_run_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            folder, tasks, *_ = prepare_fixture(Path(temp), "pilot")
            self.assertEqual(len(validate_inputs(folder, tasks, 5, None)[2]), 192 * 29)
            for run in (6, -1, True, .5):
                with self.assertRaisesRegex(ValueError, "Assignment run"):
                    validate_inputs(folder, tasks, run, None)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is installed on the model host")
class MeasurementExportTests(unittest.TestCase):
    def test_computation_converts_weights_and_disables_reduced_precision_matmul(self):
        import torch

        model = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
        original = model.weight.detach().float().clone()
        cuda_tf32 = torch.backends.cuda.matmul.allow_tf32
        cudnn_tf32 = torch.backends.cudnn.allow_tf32
        precision = torch.get_float32_matmul_precision()
        try:
            self.assertIs(prepare_computation(model), model)
            self.assertEqual(model.weight.dtype, torch.float32)
            torch.testing.assert_close(model.weight, original, rtol=0, atol=0)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            self.assertEqual(torch.get_float32_matmul_precision(), "highest")
        finally:
            torch.set_float32_matmul_precision(precision)
            torch.backends.cuda.matmul.allow_tf32 = cuda_tf32
            torch.backends.cudnn.allow_tf32 = cudnn_tf32

    def test_disk_backed_export_matches_pilot_scores_features_and_rows(self):
        import numpy as np
        import torch

        class Tokenizer:
            chat_template, pad_token_id, eos_token_id = "fixture", 0, 0

            def encode(self, text, add_special_tokens=False):
                return [1 + ord(char) % 7 for char in text]

            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [7, 6] + self.encode(messages[0]["content"]) + [5]

        class TinyModel:
            def __call__(self, input_ids, attention_mask, use_cache, output_hidden_states):
                # Prefix-dependent causal states make padding/masking errors observable.
                hidden = (input_ids * attention_mask).cumsum(1).float().unsqueeze(-1)
                logits = hidden * torch.arange(8).reshape(1, 1, 8) / 100
                return SimpleNamespace(logits=logits, hidden_states=(hidden, hidden + 10))

        design = Design("pilot", 192, 42)
        units, tokenizer, model = generate_units(design)[:2], Tokenizer(), TinyModel()
        tasks = list(diagnostic_tasks(units))
        metadata = {"run": 1, "layers": [1], "positions": [-1, -2]}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "export"
            export_measurements(model, tokenizer, design, units, tasks, output, metadata,
                                device="cpu", batch_size=7, layers=[1])
            observed = list(read_jsonl(output / "scores.jsonl"))
            expected_vectors = {"assertions": [], "cue-only": []}
            expected_tasks = {"assertions": [], "cue-only": []}
            for task, row in zip(tasks, observed, strict=True):
                encoded = encode_task(task, tokenizer)
                scores, vectors = score_batch(model, [encoded], "cpu", 0, [1])
                for key, value in scores[0].items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(row[key], value, places=5)
                    else:
                        self.assertEqual(row[key], value)
                if task["is_target"] and task["family"] in ("heldout_assertion", "entity_cue"):
                    key = "cue-only" if task["family"] == "entity_cue" else "assertions"
                    expected_vectors[key].append(vectors[0].astype(np.float16))
                    expected_tasks[key].append(task)
            for key in expected_vectors:
                with np.load(output / key / "features.npz", allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive["features"], np.stack(expected_vectors[key]))
                rows = list(read_jsonl(output / key / "rows.jsonl"))
                self.assertEqual([row["unit_id"] for row in rows],
                                 [task["unit_id"] for task in expected_tasks[key]])
                self.assertFalse((output / key / "features.partial.npy").exists())
            self.assertEqual(read_json(output / "complete.json")["tasks"], len(tasks))
            self.assertEqual(read_json(output / "state.json")["status"], "complete")
            with self.assertRaises(FileExistsError):
                export_measurements(model, tokenizer, design, units, tasks, output, metadata,
                                    device="cpu", batch_size=7, layers=[1])

    def test_model_failure_leaves_incomplete_evidence_and_no_completion(self):
        class Tokenizer:
            pad_token_id, eos_token_id = 0, 0

            def encode(self, text, add_special_tokens=False):
                return [1, 2]

        def broken_model(**kwargs):
            raise RuntimeError("fixture failure")

        design = Design("pilot", 192, 42)
        units = generate_units(design)[:1]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "export"
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                export_measurements(broken_model, Tokenizer(), design, units,
                                    list(diagnostic_tasks(units)), output, {"run": 0},
                                    device="cpu", batch_size=1, layers=[1])
            self.assertFalse((output / "complete.json").exists())
            self.assertEqual(read_json(output / "state.json")["status"], "stopped_before_completion")


if __name__ == "__main__":
    unittest.main()
