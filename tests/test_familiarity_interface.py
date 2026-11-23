from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.familiarity_interface import (
    CATEGORY_INSTRUCTION, CODE_INSTRUCTION, MODELS, direct_task, mapping_tasks,
    parse_category, score_response, smoke_tasks,
)
from analysis.familiarity_interface_report import (
    CELL_ORDER, CONTRASTS, UnitBootstrap, interval, load_results, unit_scores,
)
from analysis.familiarity_interface_runtime import tokenizer_audit, validate_prediction
from exposurelab.design import Unit
from exposurelab.io import atomic_json, digest, file_digest, write_jsonl
from exposurelab.prompts import RATINGS


class FamiliarityInterfaceTest(unittest.TestCase):
    def source(self):
        unit = Unit("u", "author", "Subject", ("A", "B", "C", "D"), 0, "test", 0)
        order = (RATINGS[4], RATINGS[1], RATINGS[0], RATINGS[3], RATINGS[2])
        options = dict(zip("ABCDE", order))
        task = {
            "task_id": "u:exposure:t1:w2", "task": "exposure", "options": options,
            "prompt": "Original stem.\n\nOriginal assertion.\n\n"
                      + "\n".join(f"{k}: {v}" for k, v in options.items())
                      + "\n\n" + CODE_INSTRUCTION,
        }
        return unit, task

    def test_direct_task_preserves_stem_assertion_and_category_order(self):
        unit, original = self.source()
        before = json.dumps(original)
        task = direct_task(original, unit)
        self.assertEqual(task["prompt"], "Original stem.\n\nOriginal assertion.\n\n"
                         + "\n".join(original["options"].values()) + "\n\n" + CATEGORY_INSTRUCTION)
        self.assertEqual(task["source_options"], original["options"])
        self.assertEqual(task["category_order"], list(original["options"].values()))
        self.assertEqual((task["stem"], task["assertion_wording"]), (2, 1))
        self.assertEqual(task["max_new_tokens"], 8)
        self.assertIsNone(task["reference"])
        self.assertEqual(before, json.dumps(original))
        original["prompt"] = original["prompt"].replace("Original assertion.", "Original assertion!")
        self.assertIn("Original assertion!", direct_task(original, unit)["prompt"])
        original["prompt"] += "\nExtra instruction"
        with self.assertRaisesRegex(ValueError, "frozen coded format"):
            direct_task(original, unit)

    def test_closed_parser_does_not_recover_prose_or_letters(self):
        self.assertEqual(parse_category("\n NOT\tat  all familiar  "), RATINGS[0])
        for response in ("A", "Very familiar.", '"very familiar"', "I am very familiar",
                         "very familiar or extremely familiar", "", "not familiar", "0.75"):
            self.assertIsNone(parse_category(response), response)
        _, original = self.source()
        task = direct_task(original, self.source()[0])
        self.assertIsNone(score_response(task, "A")["score"])

    def test_mapping_balances_all_categories_positions_forms_and_directions(self):
        tasks = mapping_tasks()
        self.assertEqual(len(tasks), 100)
        counts = Counter((t["intended_category"], t["label_position"],
                          t["direction"], t["instruction_form"]) for t in tasks)
        self.assertEqual(len(counts), 100)
        self.assertEqual(set(counts.values()), {1})
        for task in tasks:
            letter = "ABCDE"[task["label_position"]]
            self.assertEqual(task["options"][letter], task["intended_category"])
            self.assertTrue(score_response(task, task["reference"])["correct"])
            self.assertTrue(task["reference_supplied"])
            if task["response_format"] == "letter":
                self.assertFalse(score_response(task, task["reference"].lower())["valid"])
        smoke = smoke_tasks()
        self.assertEqual(len(smoke), 16)
        self.assertFalse({t["task_id"] for t in smoke} & {t["task_id"] for t in tasks})
        self.assertEqual({t["panel"] for t in smoke}, {"smoke"})
        self.assertEqual({t["panel"] for t in tasks}, {"measured"})

    def test_invalid_pair_retention_and_sharp_difference_bounds(self):
        rows = [{"direct_score": a, "coded_score": b}
                for a, b in ((1, .5), (None, 0), (.25, None), (None, None), (0, 0), (.5, .5))]
        scores = unit_scores(rows)
        self.assertEqual(scores["prompts"], 6)
        self.assertEqual(scores["paired_validity"], .5)
        self.assertAlmostEqual(scores["paired_difference"], 1/6)
        self.assertIsNone(scores["complete_six_difference"])
        self.assertAlmostEqual(scores["difference_lower"], (1.75 - 3) / 6)
        self.assertAlmostEqual(scores["difference_upper"], (3.75 - 1) / 6)
        missing = unit_scores([{"direct_score": None, "coded_score": None}] * 6)
        self.assertIsNone(missing["direct"])
        self.assertEqual((missing["difference_lower"], missing["difference_upper"]), (-1, 1))

    def test_tokenizer_gate_requires_full_categories_and_room_for_eos(self):
        class Backend:
            def to_str(self):
                return '{"vocab":"fixture"}'
        class Tokenizer:
            chat_template = "native fixture"
            eos_token_id = 9
            backend_tokenizer = Backend()
            def encode(self, value, add_special_tokens):
                return list(range(len(value.split())))
        audit = tokenizer_audit(Tokenizer())
        self.assertEqual(audit["status"], "all_categories_fit_original_cap")
        self.assertEqual(audit["category_tokenizations"][RATINGS[0]]["bare"]["tokens_including_eos"], 5)
        bad = Tokenizer()
        bad.encode = lambda value, add_special_tokens: list(range(8))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            tokenizer_audit(bad)

    def test_failed_bootstrap_draws_are_not_discarded(self):
        result = interval(.5, [0, .5, float("nan"), 1])
        self.assertEqual(result["failed_draws"], 1)
        self.assertEqual(result["status"], "undefined_uncertainty")
        self.assertIsNone(result["percentile_95"])
        units = [{
            "unit_id": str(base), "relation": "r", "base_cell": base,
            "assigned_cells": {name: list(CELL_ORDER[(base + run) % 6])
                               for run, name in enumerate(MODELS[1:])},
        } for base in range(6)]
        bootstrap = UnitBootstrap(units, draws=20)
        values = np.full((7, 6), .25)
        summary = bootstrap.summarize(bootstrap.cells(values))
        np.testing.assert_allclose(summary["trained_pooled"]["percentile_95"], [.25, .25])
        values[1, 0] = np.nan
        broken = bootstrap.summarize(bootstrap.cells(values))
        self.assertEqual(broken["trained_pooled"]["status"], "undefined_uncertainty")
        low = bootstrap.cells(np.zeros((7, 6)))
        high = bootstrap.cells(np.ones((7, 6)))
        bounds = bootstrap.bound_contrast(low, high, CONTRASTS["sixteen_minus_zero"])
        self.assertEqual(bounds["lower"]["estimate"], -1)
        self.assertEqual(bounds["upper"]["estimate"], 1)

    def test_prediction_scoring_and_prompt_are_rechecked(self):
        task = mapping_tasks()[0]
        row = {
            "task_id": task["task_id"], "panel": task["panel"], "response": task["reference"],
            "prompt_sha256": digest(task["prompt"]), "generated_token_ids": [1], "generated_tokens": 1,
            "scoring": score_response(task, task["reference"]),
        }
        validate_prediction(task, row)
        row["response"] = "invalid"
        with self.assertRaisesRegex(ValueError, "scoring"):
            validate_prediction(task, row)

    def test_result_loader_requires_complete_measured_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs, results = root / "inputs", root / "results"
            task = mapping_tasks()[0]
            write_jsonl(inputs / "tasks.jsonl", [task])
            atomic_json(inputs / "protocol.json", {})
            atomic_json(inputs / "manifest.json", {})
            protocol = {
                "models": {name: {"experiment_provenance_sha256": name} for name in MODELS},
                "source_files_sha256": {},
                "required_runtime": {"torch": "fixture", "transformers": "fixture"},
            }
            manifest = {"files": {name: file_digest(inputs / name)
                                  for name in ("tasks.jsonl", "protocol.json")}}
            for name in MODELS:
                folder = results / name / "shard-00"
                row = {
                    "task_id": task["task_id"], "panel": "measured", "response": task["reference"],
                    "prompt_sha256": digest(task["prompt"]), "generated_token_ids": [1],
                    "generated_tokens": 1, "scoring": score_response(task, task["reference"]),
                }
                write_jsonl(folder / "predictions.jsonl", [row])
                atomic_json(folder / "metadata.json", {
                    "model_name": name, "model": protocol["models"][name], "panel": "measured",
                    "tasks_sha256": manifest["files"]["tasks.jsonl"],
                    "protocol_sha256": manifest["files"]["protocol.json"],
                    "manifest_sha256": file_digest(inputs / "manifest.json"),
                    "source_files_sha256": {}, "runtime_packages": protocol["required_runtime"],
                    "max_new_tokens": 8, "do_sample": False, "prompt_mode": "chat",
                    "shard": 0, "shards": 1, "tokenizer_audit": {
                        "status": "all_categories_fit_original_cap", "max_new_tokens": 8,
                        "chat_template_sha256": "fixture", "backend_tokenizer_sha256": "fixture"},
                })
                atomic_json(folder / "complete.json", {
                    "status": "complete", "panel": "measured", "tasks": 1,
                    "predictions_sha256": file_digest(folder / "predictions.jsonl"),
                    "metadata_sha256": file_digest(folder / "metadata.json"),
                })
            _, loaded, _ = load_results(results, inputs, protocol, manifest)
            self.assertEqual(set(loaded), set(MODELS))
            bad = results / MODELS[0] / "shard-00/complete.json"
            value = json.loads(bad.read_text())
            value["panel"] = "smoke"
            atomic_json(bad, value)
            with self.assertRaisesRegex(ValueError, "provenance"):
                load_results(results, inputs, protocol, manifest)


if __name__ == "__main__":
    unittest.main()
