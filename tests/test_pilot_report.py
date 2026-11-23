import tempfile
from pathlib import Path
import unittest

from analysis.pilot_report import acquisition_cells, task_summary, verify_predictions
from analysis.format_pilot import INSTRUCTIONS, reformat
from exposurelab.controls import frequency_controls
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.io import atomic_json, digest, file_digest, write_jsonl


class PilotReportTest(unittest.TestCase):
    def test_format_trials_preserve_question_and_correct_label(self):
        task = frequency_controls(42)[0]
        question = task["prompt"].split("\n\nA:")[0]
        for variant in INSTRUCTIONS:
            changed = reformat(task, variant)
            for key in ("unit_id", "correct", "options", "option_values", "reference"):
                self.assertEqual(changed[key], task[key])
            self.assertTrue(changed["prompt"].startswith(question))
            self.assertNotEqual(changed["task_id"], task["task_id"])
        with self.assertRaises(ValueError):
            reformat({**task, "prompt": "different question"}, "letter_only")

    def test_format_diagnostic_does_not_relax_strict_scoring(self):
        tasks = {"t": {"options": {"A": "ginger", "B": "elm"}, "correct": "A"}}
        rows = [{
            "task_id": "t", "task": "frequency_control", "response": "A: ginger",
            "correct": False, "valid_label": False, "abstained": None,
            "option_mass": .99, "expected_score": .9,
            "option_probabilities": {"A": .9, "B": .1},
        }]
        report = task_summary(rows, tasks)["frequency_control"]
        self.assertEqual(report["correct_mean"], 0)
        self.assertEqual(report["valid_label_mean"], 0)
        self.assertEqual(report["diagnostic_leading_label_accuracy"], 1)
        rows[0]["response"] = "A or B"
        self.assertEqual(task_summary(rows, tasks)["frequency_control"]
                         ["diagnostic_leading_label_parseable"], 0)

    def test_tied_likelihood_is_not_scored_using_label_order(self):
        tasks = {"t": {"options": {"A": "ginger", "B": "elm"}, "correct": "B"}}
        rows = [{
            "task_id": "t", "task": "frequency_control", "response": "A",
            "correct": False, "valid_label": True, "abstained": None,
            "option_mass": 1, "expected_score": .5,
            "option_probabilities": {"A": .5, "B": .5},
        }]
        self.assertEqual(task_summary(rows, tasks)["frequency_control"]
                         ["diagnostic_label_likelihood_accuracy_ties_fractional"], .5)

    def test_known_acquisition_and_null(self):
        design = Design("pilot", 192, 42)
        units = generate_units(design)
        for run in range(6):
            rows = [{"unit_id": u.unit_id, "task": "answer_choice",
                     "correct": assigned_cell(design, u, run)[1] == 16} for u in units]
            report = acquisition_cells(rows, design, units, run)
            self.assertEqual(report["high_minus_zero_accuracy"], 1)
            for row in rows:
                row["correct"] = True
            self.assertEqual(acquisition_cells(rows, design, units, run)
                             ["high_minus_zero_accuracy"], 0)
            with self.assertRaises(ValueError):
                acquisition_cells(rows + [rows[0]], design, units, run)

    def test_verified_prediction_chain_rejects_tampering_and_wrong_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = {"task_id": "t", "unit_id": "u", "task": "exposure",
                    "split": "test", "template": 0, "reference": None}
            tasks = root / "tasks.jsonl"
            write_jsonl(tasks, [task])
            folder = root / "evaluation"
            shard = folder / "shard-00"
            write_jsonl(shard / "predictions.jsonl", [task])
            identity = {"model": "model", "revision": "a" * 40}
            metadata = {"model": identity, "tasks_sha256": file_digest(tasks),
                        "shard": 0, "shards": 1}
            atomic_json(shard / "metadata.json", metadata)
            prediction_hash = file_digest(shard / "predictions.jsonl")
            atomic_json(shard / "complete.json", {
                "status": "complete", "predictions_sha256": prediction_hash,
                "metadata_sha256": digest(metadata),
            })
            atomic_json(folder / "complete.json", {
                "status": "complete", "tasks": 1, "tasks_sha256": file_digest(tasks),
                "shard_predictions_sha256": {"0": prediction_hash},
            })
            self.assertEqual(verify_predictions(folder, tasks, identity), [task])
            with self.assertRaises(ValueError):
                verify_predictions(folder, tasks, {**identity, "revision": "b" * 40})
            write_jsonl(shard / "predictions.jsonl", [{**task, "unit_id": "other"}])
            with self.assertRaises(ValueError):
                verify_predictions(folder, tasks, identity)


if __name__ == "__main__":
    unittest.main()
