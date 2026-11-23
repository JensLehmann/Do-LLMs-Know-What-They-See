from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis.main_analysis import run_primary
from analysis.main_inference import IncompleteBootstrap
from exposurelab.io import atomic_json, file_digest, read_json


def bindings(root):
    models, proofs = {}, {}
    for run in range(6):
        name = f"run-{run:02d}"
        models[name] = {"path": f"/fixture/{name}", "experiment_provenance_sha256": str(run + 1) * 64}
        path = root / (name + ".json")
        atomic_json(path, {
            "status": "main_checkpoint_all_measurements_verified", "checkpoint": name,
            "model": models[name], "protocol_sha256": "protocol",
            "likelihood_inputs": 89088, "retention_prompts": {"ifeval": 541, "ifbench": 300},
            "behavioral_blocks": ["unit", "pairs", "counterfactual"],
        })
        proofs[name] = {"verification_file": str(path), "verification_sha256": file_digest(path)}
    return {"treatment_models": models, "verified_measurements": proofs, "protocol_sha256": "protocol"}


class MainAnalysisTests(unittest.TestCase):
    def test_incomplete_bootstrap_cannot_publish_a_partial_decision_family(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unit = SimpleNamespace(unit_id="test", split="test", relation="relation", base_cell=0)
            collapsed = {run: {"scalar_primary": [], "comparison_edges_primary": {"entity": []}}
                         for run in range(6)}
            with patch("analysis.main_analysis.require_main_frame", return_value={}), \
                    patch("analysis.main_analysis.scalar_component", return_value={"component": "scalar_entity"}), \
                    patch("analysis.main_analysis.graph_component",
                          side_effect=IncompleteBootstrap("A required draw failed.")), \
                    patch("analysis.main_analysis.primary_decisions") as decisions:
                with self.assertRaises(IncompleteBootstrap):
                    run_primary(None, [unit], collapsed, {}, root / "out", input_binding=bindings(root))
                decisions.assert_not_called()
            self.assertTrue((root / "out/scalar_entity.json").exists())
            self.assertFalse((root / "out/primary-decisions.json").exists())
            self.assertFalse((root / "out/complete.json").exists())
            self.assertEqual(read_json(root / "out/state.json")["status"], "incomplete_primary_analysis")

    def test_duplicate_models_and_unverified_treatment_outputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = bindings(root)
            data["treatment_models"]["run-01"] = data["treatment_models"]["run-00"]
            with self.assertRaises(ValueError):
                run_primary(None, [], {}, {}, root / "duplicate", input_binding=data)
            data = bindings(root)
            path = root / "run-00.json"
            value = read_json(path)
            value["retention_prompts"]["ifbench"] = 299
            atomic_json(path, value)
            data["verified_measurements"]["run-00"]["verification_sha256"] = file_digest(path)
            with self.assertRaises(ValueError):
                run_primary(None, [], {}, {}, root / "incomplete", input_binding=data)
            self.assertFalse((root / "incomplete").exists())


if __name__ == "__main__":
    unittest.main()
