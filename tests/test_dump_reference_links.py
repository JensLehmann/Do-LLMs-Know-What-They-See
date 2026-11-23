import bz2
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from exposurelab.io import read_json, read_jsonl
from natural.dump_reference_links import extract


class DumpReferenceTests(unittest.TestCase):
    def test_complete_scan_checks_concatenated_stream_and_preserves_missingness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Q2 deliberately uses a different top-level key order.
            first = b'[\n{"type":"item","id":"Q1","sitelinks":{"enwiki":{"site":"enwiki","title":"One"}}},\n'
            second = b'{"id":"Q2","type":"item","sitelinks":{}},\n{"type":"item","id":"Q3","sitelinks":{}}\n]\n'
            data = bz2.compress(first) + bz2.compress(second)
            source = root / "dump.bz2"
            source.write_bytes(data)
            state = extract(source, ["Q1", "Q2", "Q9"], root / "out",
                            source_sha256=hashlib.sha256(data).hexdigest(), source_bytes=len(data),
                            snapshot_date="2026-10-19", maximum_seconds=30)
            self.assertEqual(state["status"], "complete")
            self.assertEqual(state["matched_items"], 2)
            self.assertEqual(state["fallback_parses"], 1)
            rows = list(read_jsonl(root / "out/sitelinks.jsonl"))
            self.assertEqual([row["status"] for row in rows], [
                "english_sitelink_recorded_in_snapshot", "english_sitelink_not_recorded_in_snapshot",
                "item_not_observed_in_full_snapshot"])

    def test_wrong_checksum_cannot_publish_complete_navigation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = bz2.compress(b'[\n{"type":"item","id":"Q1","sitelinks":{}}\n]\n')
            source = root / "dump.bz2";source.write_bytes(data)
            with self.assertRaises(ValueError):
                extract(source, ["Q1"], root / "out", source_sha256="0" * 64,
                        source_bytes=len(data), snapshot_date="2026-10-19", maximum_seconds=30)
            self.assertFalse((root / "out/complete.json").exists())
            self.assertEqual(read_json(root / "out/state.json")["status"], "stopped_preserve_partial")


if __name__ == "__main__":
    unittest.main()
