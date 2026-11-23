from copy import deepcopy
from pathlib import Path
import math
import tempfile
import unittest

from analysis.checkpoint_diagnostics import encode_task
from analysis.likelihood_tasks import diagnostic_tasks
from analysis.measurement_audit import (
    audit_behavior_rows, audit_feature_export, audit_retention_rows, restore_blocks,
)
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.prompts import exposure_task
from tests.test_main_observations import prediction


class Tokenizer:
    eos_token_id = 0
    chat_template = "synthetic fixture"

    def encode(self, text, **kwargs):
        return [ord(letter) for letter in text]

    def apply_chat_template(self, messages, **kwargs):
        return [1] + self.encode(messages[0]["content"]) + [2]

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens if token != self.eos_token_id)


def feature_fixture(root):
    import numpy as np
    design = Design("pilot", 192, 20261025)
    units = generate_units(design)[:2]
    tasks = list(diagnostic_tasks(units))
    tokenizer = Tokenizer()
    binding = {"source_snapshot_sha256": "source", "tasks_sha256": "tasks",
               "analysis_sources_sha256": {"measurement_export.py": "extractor"}}
    manifest = {"definitions": {"test": "synthetic feature fixture"}}
    identity = {"path": "/fixture/model", "experiment_provenance_sha256": "identity"}
    metadata = {
        "model": identity, "run": 0, "design": design.name, "binding": binding,
        "protocol_sha256": "protocol", "source_snapshot_sha256": "source",
        "tasks_sha256": "tasks", "analysis_source_sha256": "extractor",
        "layers": [8, 16, 24, 32], "positions": [-1, -2], "batch_size": 8,
        "definitions": manifest["definitions"],
    }
    atomic_json(root / "metadata.json", metadata)
    scores, rows = [], {"assertions": [], "cue-only": []}
    by_id = {unit.unit_id: unit for unit in units}
    for task in tasks:
        tokens, start = encode_task(task, tokenizer)
        count = len(tokens) - start
        scores.append({
            **{key: value for key, value in task.items() if key not in ("text", "continuation")},
            "text_sha256": digest([task["text"], task["continuation"]]),
            "input_tokens": len(tokens), "target_start": start, "scored_tokens": count,
            "log_probability": -float(count) if count else None,
            "mean_log_probability": -1. if count else None,
        })
        if task["is_target"] and task["family"] in ("heldout_assertion", "entity_cue"):
            key = "cue-only" if task["family"] == "entity_cue" else "assertions"
            unit = by_id[task["unit_id"]]
            entity, fact = assigned_cell(design, unit, 0)
            rows[key].append({
                "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                "entity_dose": entity, "fact_dose": fact, "template": task["template"],
                "last_token_ids": tokens[-2:][::-1], "text_sha256": digest(task["text"]),
            })
    write_jsonl(root / "scores.jsonl", scores)
    exports = {}
    for kind, values in rows.items():
        child = root / kind
        child.mkdir()
        np.savez_compressed(child / "features.npz", features=np.zeros((len(values), 4, 2, 3), dtype=np.float16))
        write_jsonl(child / "rows.jsonl", values)
        atomic_json(child / "metadata.json", {
            **metadata, "cue_only": kind == "cue-only",
            "features_sha256": file_digest(child / "features.npz"),
            "rows_sha256": file_digest(child / "rows.jsonl"),
        })
        exports[kind] = file_digest(child / "metadata.json")
    atomic_json(root / "complete.json", {
        "status": "complete", "tasks": len(tasks), "metadata_sha256": digest(metadata),
        "scores_sha256": file_digest(root / "scores.jsonl"), "activation_exports_sha256": exports,
    })
    return (root, design, units, tasks, manifest, binding, identity, 0, tokenizer, "protocol")


class MeasurementAuditTests(unittest.TestCase):
    def test_retention_keeps_full_caps_and_rejects_wrong_text_or_termination(self):
        tokenizer = Tokenizer()
        examples = [{"key": 1, "prompt": "Question"}]
        row = {"key": 1, "prompt": "Question", "response": "x" * 2048,
               "input_token_ids": tokenizer.apply_chat_template([{"content": "Question"}]),
               "generated_token_ids": [120] * 2048, "stop_reason": "token_limit"}
        self.assertEqual(audit_retention_rows(examples, [row], tokenizer)["stop_reasons"]["token_limit"], 1)
        for change in ("short_cap", "wrong_text", "wrong_eos", "wrong_prompt"):
            altered = deepcopy(row)
            if change == "short_cap":
                altered["generated_token_ids"].pop()
            elif change == "wrong_text":
                altered["response"] = "different"
            elif change == "wrong_eos":
                altered["stop_reason"] = "eos"
            else:
                altered["input_token_ids"] = [99]
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_retention_rows(examples, [altered], tokenizer)

    def test_option_tokens_and_prefix_aggregation_are_independently_rebuilt(self):
        design = Design("pilot", 192, 20261025)
        task = exposure_task(generate_units(design)[0], 0, 0, design.seed).to_dict()
        row = prediction(task)
        tokenizer = Tokenizer()
        row["option_prefix_spellings"] = {
            label: [{"token_ids": tokenizer.encode(text),
                     "log_probability": math.log(.8 / len(task["options"]) / 2)}
                    for text in (label, " " + label)]
            for label in task["options"]
        }
        self.assertEqual(audit_behavior_rows(iter([task]), [row], tokenizer)["tasks"], 1)
        label = next(iter(task["options"]))
        for change in ("tokens", "scores"):
            altered = deepcopy(row)
            record = altered["option_prefix_spellings"][label][0]
            record["token_ids" if change == "tokens" else "log_probability"] = [999] if change == "tokens" else -.01
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit_behavior_rows([task], [altered], tokenizer)

    def test_reused_call_restores_distinct_analysis_ids_and_missing_calls_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = {
                "task_id": "canonical", "unit_id": "one", "split": "test", "task": "answer_choice",
                "template": 0, "reference": None, "correct": "A", "prompt": "Same prompt",
                "options": {"A": "one", "B": "two"}, "option_values": {},
            }
            a, b = {**canonical, "task_id": "task-a"}, {**canonical, "task_id": "task-b", "correct": "B"}
            row = prediction(canonical)
            row.update(response="A", valid_label=True, correct=True)
            write_jsonl(root / "tasks.jsonl", [a, b])
            dispatch = {"inputs": {"unit": {"tasks": 2, "tasks_sha256": file_digest(root / "tasks.jsonl")}}}
            mapping = [{"block": "unit", "task_id": task["task_id"], "canonical_task_id": "canonical"}
                       for task in (a, b)]
            result = restore_blocks(dispatch, mapping, [canonical], [row],
                                    {"unit": root / "tasks.jsonl"}, ["unit"], root / "restored")
            restored = list(read_jsonl(Path(result["unit"]["path"])))
            self.assertEqual([r["task_id"] for r in restored], ["task-a", "task-b"])
            self.assertEqual([r["correct"] for r in restored], [True, False])
            with self.assertRaises(ValueError):
                restore_blocks(dispatch, mapping, [canonical], [],
                               {"unit": root / "tasks.jsonl"}, ["unit"], root / "missing")

    def test_feature_audit_rejects_wrong_token_interval_despite_updated_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = feature_fixture(root)
            self.assertEqual(audit_feature_export(*args, hidden_width=3)["scores"], 58)
            scores = list(read_jsonl(root / "scores.jsonl"))
            scores[0]["target_start"] += 1
            write_jsonl(root / "scores.jsonl", scores)
            complete = read_json(root / "complete.json")
            complete["scores_sha256"] = file_digest(root / "scores.jsonl")
            atomic_json(root / "complete.json", complete)
            with self.assertRaises(ValueError):
                audit_feature_export(*args, hidden_width=3)


if __name__ == "__main__":
    unittest.main()
