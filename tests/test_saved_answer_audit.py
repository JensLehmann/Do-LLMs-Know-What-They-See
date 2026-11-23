import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from analysis.saved_answer_audit import audit
from exposurelab.design import Design, generate_units
from exposurelab.io import atomic_json, digest, file_digest, read_json, write_jsonl


class SavedAuditTests(unittest.TestCase):
    def fixture(self, root):
        design = Design("audit-test", 192, 91)
        units = generate_units(design)
        write_jsonl(root / "units.jsonl", [asdict(u) for u in units])
        atomic_json(root / "design.json", {"design": asdict(design)})
        provenance = {"status": "complete", "identity": "test-only"}
        atomic_json(root / "model.json", provenance)
        rows = [{"unit_id": u.unit_id, "task": "answer_free", "split": u.split,
                 "response": "Answer: " + u.target, "reference": u.target, "correct": False}
                for u in units if u.split in ("validation", "test")]
        write_jsonl(root / "shard/predictions.jsonl", rows)
        atomic_json(root / "shard/complete.json",
                    {"predictions_sha256": file_digest(root / "shard/predictions.jsonl")})
        atomic_json(root / "shard/metadata.json",
                    {"model": {"experiment_provenance_sha256": digest(provenance)}})

    def call(self, root):
        audit([root / "shard/predictions.jsonl"], root / "units.jsonl",
              root / "design.json", root / "model.json", 0, root / "audit")

    def test_preserves_strict_scores_and_recovers_explicit_wrappers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            self.call(root)
            rows = read_json(root / "audit/summary.json")["summary"]
            self.assertEqual(sum(x["n"] for x in rows), 144)
            self.assertEqual(sum(x["strict_correct"] for x in rows), 0)
            self.assertEqual(sum(x["recovered_correct"] for x in rows), 144)

    def test_rejects_other_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            atomic_json(root / "model.json", {"identity": "different"})
            with self.assertRaisesRegex(ValueError, "expected trained checkpoint"):
                self.call(root)

    def test_rejects_modified_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            with (root / "shard/predictions.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "completion record"):
                self.call(root)


if __name__ == "__main__":
    unittest.main()
