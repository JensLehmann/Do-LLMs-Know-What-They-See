from collections import Counter
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from analysis.confidence_controls import analyze, prepare, visible_tasks
from analysis.development_followup import prepare as prepare_pilot
from analysis.position_followup import stable_model_identity
from exposurelab.design import Design, design_manifest, generate_units
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl


def fake_shards(root, tasks_path, identity, visible):
    tasks = list(read_jsonl(tasks_path))
    for shard in range(4):
        directory = root / f"shard-{shard:02d}"
        rows = []
        for task in tasks[shard::4]:
            row = {"task_id": task["task_id"]}
            if task["kind"] == "probability":
                row.update(response="100" if visible else "0", probability=1.0 if visible else 0.0)
            elif task["kind"] == "instruction":
                row.update(response=task["reference"], exact_correct=True)
            else:
                row.update(response=task["reference"], code_correct=False)
            rows.append(row)
        write_jsonl(directory / "predictions.jsonl", rows)
        atomic_json(directory / "metadata.json", {
            "model": identity, "tasks_sha256": file_digest(tasks_path), "shards": 4, "shard": shard})
        atomic_json(directory / "complete.json", {
            "status": "complete", "tasks": len(rows),
            "predictions_sha256": file_digest(directory / "predictions.jsonl"),
            "metadata_sha256": file_digest(directory / "metadata.json")})


class ConfidenceControlTest(unittest.TestCase):
    def test_visible_context_preserves_the_exact_fact_and_name_only_task(self):
        free = {
            "item_id": "u", "subject": "Saren Chronicle", "reference": "Vora Person",
            "question": "Who authored Saren Chronicle?", "relation": "author",
        }
        answer, confidence = visible_tasks(free)
        self.assertIn("Vora Person", answer["visible_statement"])
        self.assertIn(answer["visible_statement"], confidence["prompt"])
        self.assertIn(free["question"], answer["prompt"])
        self.assertIn("from 0 to 100", confidence["prompt"])
        self.assertTrue(answer["reference_supplied"] and confidence["reference_supplied"])
        self.assertFalse(answer["options_shown"] or confidence["score_codes"])
        self.assertNotIn("visible_statement", free)

    def test_full_fixture_preserves_zero_reports_and_checks_stored_probabilities(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design = Design("followup32-development", 384, 20261029)
            units = generate_units(design)
            write_jsonl(root / "design/units.jsonl", (asdict(u) for u in units))
            atomic_json(root / "design/manifest.json", design_manifest(design, units))
            pilot, diagnostic = root / "pilot", root / "diagnostic"
            prepare_pilot(root / "design", pilot / "inputs")
            prepare(pilot / "inputs/tasks.jsonl", diagnostic / "inputs")
            tasks = list(read_jsonl(diagnostic / "inputs/tasks.jsonl"))
            for shard in range(4):
                self.assertEqual(Counter(t["variant"] for t in tasks[shard::4]),
                                 {"visible_free": 96, "visible_confidence": 96, "copy_number": 8})
            bindings = {}
            for name, identity in (
                ("baseline", {"model": "fixture/base", "revision": "a"*40}),
                ("trained", {"path": "/fixture/trained", "experiment_provenance_sha256": "b"*64}),
            ):
                fake_shards(pilot / name, pilot / "inputs/tasks.jsonl", identity, False)
                fake_shards(diagnostic / name / "results", diagnostic / "inputs/tasks.jsonl", identity, True)
                bindings[name] = {"identity": stable_model_identity(identity)}
            atomic_json(diagnostic / "policy.json", {
                "models": bindings, "tasks_sha256": file_digest(diagnostic / "inputs/tasks.jsonl")})
            atomic_json(diagnostic / "state.json", {
                "status": "complete", "policy_sha256": file_digest(diagnostic / "policy.json")})
            analyze(pilot, diagnostic, root / "report")
            report = read_json(root / "report/report.json")
            for model in report["summaries"]:
                self.assertEqual(model["conditions"]["memory_only"]["zero_confidence_count"], 384)
                self.assertEqual(model["conditions"]["memory_only"]["mean_bias"], -1)
                self.assertEqual(model["conditions"]["answer_visible"]["mean_confidence"], 1)
                self.assertEqual(model["conditions"]["answer_visible"]["correct_answers"], 384)
                self.assertEqual(model["number_copy"]["correct"], 32)
            path = diagnostic / "trained/results/shard-00/predictions.jsonl"
            rows = list(read_jsonl(path))
            next(r for r in rows if "probability" in r)["probability"] = 0
            write_jsonl(path, rows)
            completion = read_json(path.parent / "complete.json")
            completion["predictions_sha256"] = file_digest(path)
            atomic_json(path.parent / "complete.json", completion)
            with self.assertRaisesRegex(ValueError, "Stored probability"):
                analyze(pilot, diagnostic, root / "damaged-report")


if __name__ == "__main__":
    unittest.main()
