import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from analysis.expanded_archive import archive, evidence_files
from exposurelab.io import file_digest


class ExpandedArchiveTest(unittest.TestCase):
    def test_archive_preserves_exact_evidence_and_records_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            evidence = root / "study" / "responses.jsonl"
            evidence.parent.mkdir()
            evidence.write_text('{"answer":"Nerava City"}\n')
            destination = root / "result.tar.gz"
            with patch("analysis.expanded_archive.evidence_files", return_value=[evidence]):
                result = archive(root, destination)
            self.assertEqual(result["archive_sha256"], file_digest(destination))
            with tarfile.open(destination) as tar:
                self.assertEqual(tar.extractfile("study/responses.jsonl").read(), evidence.read_bytes())
                manifest = json.load(tar.extractfile("bundle-manifest.json"))
                self.assertEqual(manifest["files"]["study/responses.jsonl"]["sha256"],
                                 file_digest(evidence))
            with self.assertRaises(FileExistsError):
                archive(root, destination)

    def test_mutation_during_packaging_cannot_receive_complete_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            evidence, destination = root / "response.json", root / "result.tar.gz"
            evidence.write_text('{"correct":true}')
            original = tarfile.TarFile.gettarinfo

            def change_after_snapshot(tar, name, *args, **kwargs):
                evidence.write_text('{"correct":null}')  # Same length, different bytes.
                return original(tar, name, *args, **kwargs)

            with patch("analysis.expanded_archive.evidence_files", return_value=[evidence]):
                with patch.object(tarfile.TarFile, "gettarinfo", change_after_snapshot):
                    with self.assertRaisesRegex(ValueError, "Archived bytes differ"):
                        archive(root, destination)
            self.assertFalse(destination.exists())
            self.assertFalse(destination.with_name(destination.name + ".json").exists())
            self.assertTrue(destination.with_name(destination.name + ".incomplete").exists())

    def test_partial_analysis_is_rejected_before_packaging(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            analysis = root / "expanded-analysis-v1"
            analysis.mkdir()
            (analysis / "report.json").write_text('{"status":"partial"}')
            (analysis / "complete.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "complete verified"):
                evidence_files(root)


if __name__ == "__main__":
    unittest.main()
