from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

from analysis.development_followup import prepare
from analysis.position_followup import build, stable_model_identity
from analysis.position_report import analyze
from exposurelab.design import Design, design_manifest, generate_units
from exposurelab.io import atomic_json, file_digest, read_jsonl, write_jsonl


def write_fake_shards(root, tasks_path, identity, *, source):
    """Synthetic deterministic outputs only; no model inference."""
    tasks = list(read_jsonl(tasks_path))
    for shard in range(4):
        directory = root / f"shard-{shard:02d}"
        rows = []
        for task in tasks[shard::4]:
            if task["kind"] == "probability":
                response = "50"
            elif task["kind"] == "instruction":
                response = task["reference"]
            elif task["score_codes"]:
                response = task["correct_code"]
                if source and task["kind"] == "fact" and task["variant"] == "option_code":
                    response = next(k for k in task["options"] if k != task["correct_code"])
            else:
                response = task["reference"]
                if source and task["kind"] == "fact" and task["variant"] == "free_name":
                    response = next(c for c in task["candidates"] if c != task["reference"])
            row = {"task_id": task["task_id"], "response": response}
            if task["kind"] == "fact":
                row["code_correct"] = response == task["correct_code"]
            rows.append(row)
        write_jsonl(directory / "predictions.jsonl", rows)
        atomic_json(directory / "metadata.json", {
            "model": identity, "tasks_sha256": file_digest(tasks_path), "shards": 4, "shard": shard})
        atomic_json(directory / "complete.json", {
            "status": "complete", "tasks": len(rows),
            "predictions_sha256": file_digest(directory / "predictions.jsonl"),
            "metadata_sha256": file_digest(directory / "metadata.json")})


class PositionReportTest(unittest.TestCase):
    def test_complete_fixture_preserves_source_answers_and_known_paired_effect(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            design_path = root / "design"
            design = Design("followup32-development", 384, 20261029)
            units = generate_units(design)
            write_jsonl(design_path / "units.jsonl", (asdict(u) for u in units))
            atomic_json(design_path / "manifest.json", design_manifest(design, units))
            pilot, diagnostic = root / "pilot", root / "diagnostic"
            prepare(design_path, pilot / "inputs")
            model_bindings = {}
            for name, identity in (
                ("baseline", {"model": "fixture/base", "revision": "a"*40}),
                ("trained", {"path": "/fixture/trained", "experiment_provenance_sha256": "b"*64}),
            ):
                write_fake_shards(pilot / name, pilot / "inputs/tasks.jsonl", identity, source=True)
                build(pilot / "inputs/tasks.jsonl", pilot / name, diagnostic / name / "inputs")
                write_fake_shards(diagnostic / name / "results",
                                  diagnostic / name / "inputs/tasks.jsonl", identity, source=False)
                model_bindings[name] = {
                    "identity": stable_model_identity(identity),
                    "tasks_sha256": file_digest(diagnostic / name / "inputs/tasks.jsonl"),
                }
            atomic_json(diagnostic / "policy.json", {"models": model_bindings})
            atomic_json(diagnostic / "state.json", {
                "status": "complete", "policy_sha256": file_digest(diagnostic / "policy.json")})
            report = analyze(pilot, diagnostic, design_path, root / "report", draws=100)
            for item in report["paired_format_effects"]:
                if item["contrast"] in ("instruction_before_minus_after", "options_before_minus_after_strict"):
                    self.assertEqual(item["difference"], 1)
                    self.assertEqual(item["paired_stratified_item_95"], [1, 1])
            self.assertTrue(all(x["plain_correct_n"] == 384 for x in report["conditional_on_plain_correct"]))
            # Changing a derived prompt without its manifest is rejected.
            path = diagnostic / "trained/inputs/tasks.jsonl"
            path.write_bytes(path.read_bytes().replace(b"Which option", b"What option", 1))
            with self.assertRaises(ValueError):
                analyze(pilot, diagnostic, design_path, root / "bad-report", draws=100)


if __name__ == "__main__":
    unittest.main()
