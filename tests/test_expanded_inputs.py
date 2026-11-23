from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from analysis.expanded_inputs import verify_checkpoint
from exposurelab.checkpoints import model_files
from exposurelab.io import atomic_json, digest, file_digest
from exposurelab.ledger import ExposureLedger


class ExpandedInputProofTest(unittest.TestCase):
    def fixture(self, root):
        output, prepared, source = root / "training/run-00", root / "aligned/run-00", root / "source"
        checkpoint = output / "step-000001-deadbeef"
        (source / "exposurelab").mkdir(parents=True)
        (source / "exposurelab/fixture.py").write_text("SOURCE = 1\n")
        files = {"exposurelab/fixture.py": file_digest(source / "exposurelab/fixture.py")}
        snapshot = {"schema": 1, "files": files, "sha256": digest(files)}
        expected = {"entities": {"e": 1}, "pairs": {}, "facts": {}, "passages": 1, "cells": {}}
        policy = {"model": "fixture/model", "revision": "a"*40, "learning_rate": .00003,
                  "seeds": {"0": 7}, "total_packs": 32}
        manifest = {"run": 0, "expected_counts": expected, "packs_sha256": "b"*64}
        atomic_json(prepared / "manifest.json", manifest)
        mask_folder = root / "streaming-reference-masks-v1/run-00"
        mask_folder.mkdir(parents=True)
        (mask_folder / "spans.jsonl").write_text("{}\n")
        mask = {"status": "reference_masks_verified_not_trained",
                "packed_input_sha256": manifest["packs_sha256"],
                "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
                "spans_sha256": file_digest(mask_folder / "spans.jsonl"), "input_packs_unchanged": True}
        atomic_json(mask_folder / "manifest.json", mask)
        config = {
            **{k: policy[k] for k in ("model", "revision", "learning_rate", "total_packs")},
            "seed": 7, "global_batch_packs": 32, "world_size": 8, "microbatch_packs": 4,
            "optimizer_foreach": "false", "warmup_fraction": .03,
            "reference_kl_coefficient": 5, "reference_parameter_layout": "full_shard",
            "reference_trainable_parameters": 0, "master_parameter_dtype": "float32",
            "forward_dtype": "bfloat16", "source_snapshot_sha256": snapshot["sha256"],
            "prepared_manifest_sha256": digest(manifest),
            "reference_mask_manifest_sha256": file_digest(mask_folder / "manifest.json"),
        }
        ledger = ExposureLedger(manifest["packs_sha256"])
        ledger.commit(0, 0, 32, [{"passage_id": "p", "mentions": ["e"], "pair": None, "fact": None}])
        atomic_json(checkpoint / "ledger.json", ledger.state_dict())
        atomic_json(checkpoint / "metadata.json", {"status": "complete", "training_config": config})
        atomic_json(output / "source-snapshot.json", snapshot)
        atomic_json(output / "latest.json", {"status": "complete", "checkpoint": str(checkpoint)})
        atomic_json(output / "reference-sharding-validation.json",
                    {"status": "passed", "maximum_logit_difference": 0})
        final = output / "final-model"
        final.mkdir()
        (final / "config.json").write_text("{}\n")
        (final / "model.safetensors").write_bytes(b"integrity-test-fixture")
        atomic_json(final / "experiment-provenance.json", {
            "status": "complete", "training_config": config,
            "ledger_sha256": digest(ledger.state_dict()), "committed_passages": 1,
            "model_files_sha256": model_files(final),
        })
        return output, prepared, expected, policy, source, checkpoint

    def test_complete_proof_and_weight_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            output, prepared, expected, policy, source, _ = self.fixture(Path(temp))
            proof = verify_checkpoint(output, prepared, expected, policy, 0, source)
            self.assertEqual(proof["status"], "weights_config_and_optimizer_ledger_verified")
            (output / "final-model/model.safetensors").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_checkpoint(output, prepared, expected, policy, 0, source)

    def test_partial_or_wrong_exposure_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            output, prepared, expected, policy, source, checkpoint = self.fixture(Path(temp))
            wrong = deepcopy(expected)
            wrong["entities"]["e"] = 2
            with self.assertRaises(ValueError):
                verify_checkpoint(output, prepared, wrong, policy, 0, source)
            atomic_json(output / "latest.json",
                        {"status": "incomplete_time_limit", "checkpoint": str(checkpoint)})
            with self.assertRaises(ValueError):
                verify_checkpoint(output, prepared, expected, policy, 0, source)

    def test_reference_mask_mutation_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output, prepared, expected, policy, source, _ = self.fixture(root)
            (root / "streaming-reference-masks-v1/run-00/spans.jsonl").write_text('{"changed":true}\n')
            with self.assertRaises(ValueError):
                verify_checkpoint(output, prepared, expected, policy, 0, source)


if __name__ == "__main__":
    unittest.main()
