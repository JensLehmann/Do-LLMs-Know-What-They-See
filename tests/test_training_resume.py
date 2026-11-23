from pathlib import Path
import tempfile
import unittest

from analysis.training_resume import expected_training_config, validate_partial_checkpoint
from exposurelab.io import atomic_json, read_json
from tests.test_main_checkpoints import fixture


def partial_fixture(root):
    study, prepared, protocol_path, folder = fixture(root)
    protocol = read_json(protocol_path)
    checkpoint = folder / "step-000100-acde1234"
    checkpoint.mkdir()
    job = protocol["training"]["treatments"][0]
    config = expected_training_config(protocol, job, read_json(prepared / "manifest.json"))
    atomic_json(checkpoint / "metadata.json",
                {"status": "incomplete_time_limit", "training_config": config})
    ledger = {"schema": 1, "source_sha256": "packs", "next_update": 100, "next_pack": 3200,
              "entities": {"e": 1}, "pairs": {}, "facts": {}, "passage_ids": ["p"]}
    atomic_json(checkpoint / "ledger.json", ledger)
    for rank in range(8):
        (checkpoint / f"rank-{rank:02d}.pt").write_bytes(b"fixture rank bytes, never deserialized")
    atomic_json(folder / "latest.json",
                {"status": "incomplete_time_limit", "checkpoint": str(checkpoint)})
    return study, prepared, protocol, checkpoint


class TrainingResumeTests(unittest.TestCase):
    def test_handoff_revalidates_every_rank_byte(self):
        with tempfile.TemporaryDirectory() as folder:
            study, prepared, protocol, checkpoint = partial_fixture(Path(folder))
            evidence = validate_partial_checkpoint(study, "run-00", prepared, protocol)
            self.assertEqual(len(evidence["files_sha256"]), 10)
            self.assertEqual(evidence, validate_partial_checkpoint(
                study, "run-00", prepared, protocol, prior_evidence=evidence))
            (checkpoint / "rank-07.pt").write_bytes(b"changed rank")
            with self.assertRaisesRegex(ValueError, "recorded handoff"):
                validate_partial_checkpoint(
                    study, "run-00", prepared, protocol, prior_evidence=evidence)

    def test_wrong_seed_missing_rank_or_inconsistent_cursor_cannot_resume(self):
        for change in ("seed", "rank", "cursor"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                study, prepared, protocol, checkpoint = partial_fixture(Path(folder))
                if change == "rank":
                    (checkpoint / "rank-03.pt").unlink()
                elif change == "seed":
                    metadata = read_json(checkpoint / "metadata.json")
                    metadata["training_config"]["seed"] += 1
                    atomic_json(checkpoint / "metadata.json", metadata)
                else:
                    ledger = read_json(checkpoint / "ledger.json")
                    ledger["next_pack"] += 1
                    atomic_json(checkpoint / "ledger.json", ledger)
                with self.assertRaises(ValueError):
                    validate_partial_checkpoint(study, "run-00", prepared, protocol)

    def test_in_progress_checkpoint_requires_explicit_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            study, prepared, protocol, checkpoint = partial_fixture(Path(folder))
            latest_path = checkpoint.parent / "latest.json"
            value = read_json(latest_path)
            value["status"] = "in_progress"
            atomic_json(latest_path, value)
            with self.assertRaisesRegex(ValueError, "normally time-limited"):
                validate_partial_checkpoint(study, "run-00", prepared, protocol)


if __name__ == "__main__":
    unittest.main()
