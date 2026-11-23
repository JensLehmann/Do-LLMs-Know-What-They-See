from pathlib import Path
import tempfile
import unittest

from exposurelab.checkpoints import model_files, prune_checkpoints, verify_model_files
from exposurelab.io import atomic_json
from exposurelab.runtime import model_identity


class CheckpointTests(unittest.TestCase):
    def test_model_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            atomic_json(path / "config.json", {"model_type": "test"})
            (path / "model.safetensors").write_bytes(b"example weights")
            recorded = model_files(path)
            atomic_json(path / "experiment-provenance.json",
                        {"status": "complete", "model_files_sha256": recorded})
            self.assertEqual(model_identity(str(path), None)["path"], str(path.resolve()))
            (path / "model.safetensors").write_bytes(b"changed weights")
            with self.assertRaises(ValueError):
                model_identity(str(path), None)

    def test_missing_weights_and_unrecorded_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            atomic_json(path / "config.json", {})
            with self.assertRaises(ValueError):
                model_files(path)
            (path / "model.safetensors").write_bytes(b"weights")
            recorded = model_files(path)
            (path / "tokenizer.json").write_text("{}")
            with self.assertRaises(ValueError):
                verify_model_files(path, recorded)

    def test_retention_preserves_current_previous_foreign_and_partial(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            paths = []
            for step in range(4):
                path = output / f"step-{step:06d}-aabbccdd"
                path.mkdir()
                atomic_json(path / "metadata.json", {"training_config": {"run": 1}})
                paths.append(path)
            foreign = output / "step-999999-aabbccdd"
            foreign.mkdir()
            atomic_json(foreign / "metadata.json", {"training_config": {"run": 2}})
            partial = output / ".step-000009-aabbccdd"
            partial.mkdir()
            atomic_json(output / "latest.json", {"checkpoint": str(paths[-1])})
            self.assertEqual(set(prune_checkpoints(output)), {paths[0].name, paths[1].name})
            self.assertTrue(all(path.exists() for path in [*paths[2:], foreign, partial]))
            self.assertEqual(prune_checkpoints(output), [])


if __name__ == "__main__":
    unittest.main()
