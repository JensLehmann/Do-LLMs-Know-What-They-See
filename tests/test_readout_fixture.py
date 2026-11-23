"""Synthetic CPU fixture for the complete pilot readout artifact path."""

from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from analysis.readout_diagnostic import main
from exposurelab.design import Design, assigned_cell, design_manifest, generate_units
from exposurelab.io import atomic_json, digest, file_digest, read_json, write_jsonl


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Numerical libraries live on the model host")
class ReadoutFixtureTest(unittest.TestCase):
    def test_known_signal_and_transfer_failure_through_saved_artifacts(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            design = Design("pilot", 192, 42)
            units = generate_units(design)
            write_jsonl(root / "design/units.jsonl", (asdict(u) for u in units))
            atomic_json(root / "design/manifest.json", design_manifest(design, units))
            identity = {"model": "synthetic-unit-fixture", "revision": "a" * 40}
            rng = np.random.default_rng(42)
            for name in ("model", "original"):
                diag = root / name
                parent = {"model": identity, "run": 0, "layers": [1], "positions": [-1, -2]}
                atomic_json(diag / "metadata.json", parent)
                exports = {}
                for export in ("assertions", "cue-only"):
                    rows, vectors = [], []
                    for unit in units:
                        m, f = assigned_cell(design, unit, 0)
                        label = int(f == 16)
                        for template in (range(1) if export == "cue-only" else range(2)):
                            values = rng.normal(0, .02, (1, 2, 4))
                            if name == "model" and export == "assertions":
                                values[:] = 0
                                values[:, :, 0] = (2 * label - 1) * (1 if template == 0 else -1)
                            elif export == "cue-only":
                                values[:] = m
                            vectors.append(values)
                            rows.append({"unit_id": unit.unit_id, "split": unit.split,
                                         "relation": unit.relation, "template": template,
                                         "entity_dose": m, "fact_dose": f})
                    folder = diag / export
                    folder.mkdir(parents=True)
                    np.savez_compressed(folder / "features.npz", features=np.stack(vectors))
                    write_jsonl(folder / "rows.jsonl", rows)
                    atomic_json(folder / "metadata.json", {
                        **parent, "cue_only": export == "cue-only",
                        "features_sha256": file_digest(folder / "features.npz"),
                        "rows_sha256": file_digest(folder / "rows.jsonl"),
                    })
                    exports[export] = file_digest(folder / "metadata.json")
                likelihoods = []
                for unit in units:
                    for family, count in (("heldout_assertion", 2), ("answer_likelihood", 1)):
                        for template in range(count):
                            likelihoods.append({"unit_id": unit.unit_id, "family": family,
                                                "template": template, "is_target": True,
                                                "log_probability": -2, "mean_log_probability": -1})
                write_jsonl(diag / "scores.jsonl", likelihoods)
                atomic_json(diag / "complete.json", {
                    "status": "complete", "metadata_sha256": digest(parent),
                    "scores_sha256": file_digest(diag / "scores.jsonl"),
                    "activation_exports_sha256": exports,
                })
            tasks = [{"task_id": f"{u.unit_id}:exposure:t{template}:w{wording}",
                      "unit_id": u.unit_id, "split": u.split, "task": "exposure",
                      "template": template, "reference": None}
                     for u in units for template in range(2) for wording in range(3)]
            task_path = root / "tasks.jsonl"
            write_jsonl(task_path, tasks)
            shard = root / "evaluations/shard-00"
            write_jsonl(shard / "predictions.jsonl",
                        ({**task, "expected_score": .5} for task in tasks))
            meta = {"model": identity, "tasks_sha256": file_digest(task_path),
                    "shards": 1, "shard": 0}
            atomic_json(shard / "metadata.json", meta)
            predictions_hash = file_digest(shard / "predictions.jsonl")
            atomic_json(shard / "complete.json", {
                "status": "complete", "metadata_sha256": digest(meta),
                "predictions_sha256": predictions_hash,
            })
            atomic_json(root / "evaluations/complete.json", {
                "status": "complete", "tasks": len(tasks), "tasks_sha256": file_digest(task_path),
                "shard_predictions_sha256": {"0": predictions_hash},
            })
            arguments = [
                "readout", "--design", str(root / "design"), "--run", "0",
                "--diagnostics", str(root / "model"), "--original-diagnostics", str(root / "original"),
                "--evaluations", str(root / "evaluations"), "--tasks", str(task_path),
                "--output", str(root / "results"),
            ]
            with patch.object(sys, "argv", arguments):
                main()
            report = read_json(root / "results/report.json")
            self.assertEqual(report["families"]["assertion_probe"]["test_auc"], 1)
            self.assertEqual(report["families"]["assertion_probe"]["wording_transfer_test_auc"], 0)
            self.assertEqual(report["families"]["calibrated_verbal"]["test_auc"], .5)
            self.assertEqual(report["families"]["counts"]["test_auc"], .5)
            self.assertEqual(report["families"]["assertion_probe"]["test_units"], 64)
            complete = read_json(root / "results/complete.json")
            self.assertEqual(complete["report_sha256"], file_digest(root / "results/report.json"))


if __name__ == "__main__":
    unittest.main()
