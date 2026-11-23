from pathlib import Path
import tempfile
import unittest

from analysis.main_checkpoints import certify_main_checkpoint, completed_main_checkpoint, copy_verified_model
from exposurelab.checkpoints import model_files
from exposurelab.io import atomic_json, digest, file_digest, read_json


def fixture(root):
    study, prepared = root / "study", root / "prepared"
    prepared.mkdir()
    manifest = {
        "packs": 141600, "packs_sha256": "packs",
        "expected_counts": {"entities": {"e": 1}, "pairs": {}, "facts": {}, "passages": 1},
    }
    atomic_json(prepared / "manifest.json", manifest)
    jobs = [{"name": f"run-{run:02d}", "seed": 2026102711 + run,
             "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
             "packs_sha256": "packs", "mask_manifest_sha256": "mask"} for run in range(6)]
    control = {**jobs[0], "name": "matched-control"}
    settings = {
        "updates": 4425, "total_packs": 141600, "block_size": 2048,
        "learning_rate": .00003, "global_batch_packs": 32, "warmup_fraction": .03,
        "reference_kl_coefficient": 5, "reference_kl_temperature": 1,
        "reference_kl_chunk_size": 128, "world_size": 8, "master_parameter_dtype": "float32",
        "forward_dtype": "bfloat16", "reference_dtype": "bfloat16",
        "treatments": jobs, "matched_control": control,
    }
    protocol = {"status": "frozen", "units": 3072, "model": "fixture/model",
                "revision": "1" * 40, "scientific_source": {"sha256": "science"},
                "training": settings}
    protocol_path = root / "protocol.json"
    atomic_json(protocol_path, protocol)
    config = {
        "model": protocol["model"], "revision": protocol["revision"],
        "source_snapshot_sha256": "science", "prepared_manifest_sha256": digest(manifest),
        "reference_mask_manifest_sha256": "mask", "seed": 2026102711,
        "reference_trainable_parameters": 0, "reference_model": protocol["model"],
        "reference_revision": protocol["revision"],
        "reference_kl_direction": "KL(original_reference || student)",
        "background_only": False, "document_attention": "block_diagonal_causal",
        **{key: settings[key] for key in ("learning_rate", "global_batch_packs", "total_packs",
             "warmup_fraction", "reference_kl_coefficient", "reference_kl_temperature",
             "reference_kl_chunk_size", "world_size", "master_parameter_dtype",
             "forward_dtype", "reference_dtype", "block_size")},
    }
    folder = study / "training/run-00"
    checkpoint, model = folder / "step-004425-acde1234", folder / "final-model"
    checkpoint.mkdir(parents=True)
    model.mkdir()
    atomic_json(checkpoint / "metadata.json", {"status": "complete", "training_config": config})
    ledger = {"schema": 1, "source_sha256": "packs", "next_update": 4425, "next_pack": 141600,
              "entities": {"e": 1}, "pairs": {}, "facts": {}, "passage_ids": ["p"]}
    atomic_json(checkpoint / "ledger.json", ledger)
    atomic_json(folder / "latest.json", {"status": "complete", "checkpoint": str(checkpoint)})
    atomic_json(model / "config.json", {"model_type": "fixture"})
    (model / "model.safetensors").write_bytes(b"fixture bytes; no model is loaded")
    provenance = {"status": "complete", "training_config": config, "ledger_sha256": digest(ledger),
                  "committed_passages": 1, "model_files_sha256": model_files(model)}
    atomic_json(model / "experiment-provenance.json", provenance)
    atomic_json(folder / "main-verification.json", {
        "status": "complete_and_verified", "protocol_sha256": file_digest(protocol_path),
        "model_identity": {"path": str(model.resolve()), "experiment_provenance_sha256": digest(provenance)},
        "ledger_sha256": digest(ledger),
    })
    return study, prepared, protocol_path, folder


class MainCheckpointTests(unittest.TestCase):
    def test_controller_certificate_requires_verified_weight_bytes(self):
        for corrupt in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                study, prepared, protocol, folder = fixture(Path(directory))
                (folder / "main-verification.json").unlink()
                if corrupt:
                    (folder / "final-model/model.safetensors").write_bytes(b"changed")
                    with self.assertRaises(ValueError):
                        certify_main_checkpoint(
                            study, "run-00", prepared, protocol, file_digest(protocol))
                    self.assertFalse((folder / "main-verification.json").exists())
                else:
                    gate = certify_main_checkpoint(
                        study, "run-00", prepared, protocol, file_digest(protocol))
                    self.assertEqual(gate, completed_main_checkpoint(
                        study, "run-00", prepared, protocol, file_digest(protocol)))
                    before = (folder / "main-verification.json").read_bytes()
                    certify_main_checkpoint(study, "run-00", prepared, protocol, file_digest(protocol))
                    self.assertEqual(before, (folder / "main-verification.json").read_bytes())

    def test_verified_copy_preserves_bytes_and_logical_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            study, prepared, protocol, folder = fixture(root)
            gate = completed_main_checkpoint(study, "run-00", prepared, protocol, file_digest(protocol))
            receipt = copy_verified_model(gate, root / "copy")
            self.assertEqual(receipt["status"], "main_model_copy_verified")
            self.assertEqual(receipt["origin_identity"]["experiment_provenance_sha256"],
                             receipt["execution_identity"]["experiment_provenance_sha256"])
            self.assertNotEqual(receipt["origin_identity"]["path"], receipt["execution_identity"]["path"])
            self.assertEqual((root / "copy/model.safetensors").read_bytes(),
                             (folder / "final-model/model.safetensors").read_bytes())
            self.assertFalse((root / "copy/copy-verification.json").exists())
            with self.assertRaises(ValueError):
                copy_verified_model(gate, root / "copy")

    def test_partial_dose_or_wrong_seed_is_rejected_before_measurement(self):
        for change in ("partial", "seed"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                study, prepared, protocol, folder = fixture(root)
                if change == "partial":
                    latest = read_json(folder / "latest.json")
                    latest["status"] = "incomplete_time_limit"
                    atomic_json(folder / "latest.json", latest)
                else:
                    path = folder / "final-model/experiment-provenance.json"
                    value = read_json(path)
                    value["training_config"]["seed"] += 1
                    atomic_json(path, value)
                with self.assertRaises(ValueError):
                    completed_main_checkpoint(study, "run-00", prepared, protocol, file_digest(protocol))

    def test_changed_weight_bytes_cannot_publish_a_verified_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            study, prepared, protocol, folder = fixture(root)
            gate = completed_main_checkpoint(study, "run-00", prepared, protocol, file_digest(protocol))
            (folder / "final-model/model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                copy_verified_model(gate, root / "copy")
            self.assertFalse((root / "copy").exists())
            self.assertFalse((root / "copy.copy-verification.json").exists())


if __name__ == "__main__":
    unittest.main()
