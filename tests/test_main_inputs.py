from pathlib import Path
import tempfile
import unittest

from analysis.main_inputs import checkpoint_proof, feature_files
from exposurelab.io import atomic_json, digest, file_digest


def audit():
    model = {"path": "/model", "experiment_provenance_sha256": "a" * 64}
    return {
        "status": "main_checkpoint_all_measurements_verified", "checkpoint": "run-00",
        "protocol_sha256": "protocol", "likelihood_inputs": 89088,
        "retention_prompts": {"ifeval": 541, "ifbench": 300},
        "behavioral_blocks": ["unit", "pairs", "counterfactual"],
        "model": model, "feature_audit": {"run": 0, "model": model},
        "restored_blocks": {"unit": {}, "counterfactual": {}, "pairs/run-00": {}},
    }


class MainInputsTests(unittest.TestCase):
    def test_checkpoint_assignment_and_complete_control_pair_views_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            value = audit()
            atomic_json(path, value)
            self.assertEqual(checkpoint_proof(path, file_digest(path), "run-00", "protocol"), value)
            with self.assertRaises(ValueError):
                checkpoint_proof(path, file_digest(path), "run-01", "protocol")
            value["checkpoint"] = "matched-control"
            atomic_json(path, value)
            with self.assertRaises(ValueError):
                checkpoint_proof(path, file_digest(path), "matched-control", "protocol")
            value["restored_blocks"].update({f"pairs/run-{i:02d}": {} for i in range(6)})
            atomic_json(path, value)
            self.assertEqual(checkpoint_proof(
                path, file_digest(path), "matched-control", "protocol")["checkpoint"], "matched-control")

    def test_changed_audit_and_incomplete_retention_cannot_supply_analysis_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.json"
            value = audit()
            atomic_json(path, value)
            old = file_digest(path)
            value["retention_prompts"]["ifbench"] = 299
            atomic_json(path, value)
            with self.assertRaises(ValueError):
                checkpoint_proof(path, old, "run-00", "protocol")
            with self.assertRaises(ValueError):
                checkpoint_proof(path, file_digest(path), "run-00", "protocol")

    def test_activation_metadata_cannot_be_rewritten_around_changed_feature_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = audit()["model"]
            metadata = {"model": model, "run": 0, "layers": [8, 16, 24, 32], "positions": [-1, -2]}
            atomic_json(root / "metadata.json", metadata)
            (root / "scores.jsonl").write_text("scores")
            complete = {"status": "complete", "tasks": 89088, "metadata_sha256": digest(metadata),
                        "scores_sha256": file_digest(root / "scores.jsonl"), "activation_exports_sha256": {}}
            proof = {"status": "feature_provenance_coverage_tokens_and_arrays_verified",
                     "model": model, "run": 0, "scores": 89088, "scores_sha256": complete["scores_sha256"],
                     "exports": {}}
            for kind, count in (("assertions", 6144), ("cue-only", 3072)):
                child = root / kind
                child.mkdir()
                (child / "features.npz").write_bytes(b"fixture; never loaded as an array")
                (child / "rows.jsonl").write_text("rows")
                entry = {"features_sha256": file_digest(child / "features.npz"),
                         "rows_sha256": file_digest(child / "rows.jsonl"), "shape": [count, 4, 2, 4096]}
                proof["exports"][kind] = entry
                atomic_json(child / "metadata.json", {**metadata, "cue_only": kind == "cue-only",
                    "features_sha256": entry["features_sha256"], "rows_sha256": entry["rows_sha256"]})
                complete["activation_exports_sha256"][kind] = file_digest(child / "metadata.json")
            atomic_json(root / "complete.json", complete)
            proof["complete_sha256"] = file_digest(root / "complete.json")
            self.assertEqual(feature_files(root, proof, model), metadata)
            (root / "assertions/features.npz").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                feature_files(root, proof, model)


if __name__ == "__main__":
    unittest.main()
