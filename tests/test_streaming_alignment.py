import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from analysis.streaming_alignment import align, spread, totals
from exposurelab.alignment import pack_totals, spread_masked_packs
from exposurelab.io import atomic_json, file_digest, write_jsonl
from exposurelab.packing import pack_documents


class StreamingAlignmentTest(unittest.TestCase):
    def test_stream_spread_matches_legacy_and_rejects_bad_lengths(self):
        packs = list(pack_documents(
            [{"token_ids": list(range(4, 4+n)), "record": None} for n in (3, 5, 11, 8)], 16, 0))
        self.assertEqual(totals(packs), pack_totals(packs))
        for n in range(len(packs), len(packs) + 11):
            self.assertEqual(list(spread(iter(packs), len(packs), n, 16, 0)),
                             spread_masked_packs(packs, n, 16, 0))
        with self.assertRaises(ValueError):
            list(spread(iter(packs), len(packs)+1, len(packs)+1, 16, 0))
        with self.assertRaises(ValueError):
            list(spread(iter(packs), len(packs)-1, len(packs), 16, 0))

    def test_complete_outputs_are_byte_identical_to_legacy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = []
            for run, lengths in enumerate(((13, 5, 33, 62, 7, 19), (5, 61, 12, 8, 41))):
                path = root / f"prepared-{run}"
                prepared.append(path)
                docs = [{"token_ids": [7] * (n-1) + [1], "record": None} for n in lengths]
                count = write_jsonl(path / "packs.jsonl", pack_documents(docs, 64, 0))
                write_jsonl(path / "background-packs.jsonl", pack_documents(
                    [{"token_ids": [5] * 63 + [1], "record": None}], 64, 0))
                (path / "tokenizer").mkdir()
                (path / "tokenizer/dummy.json").write_text('{"fixture":true}\n')
                atomic_json(path / "manifest.json", {
                    "design": "fixture", "model": "fixture", "revision": "a"*40, "run": run,
                    "packs": count, "block_size": 64, "pad_id": 0, "eos_id": 1,
                    "packs_sha256": file_digest(path / "packs.jsonl"),
                    "background_packs_sha256": file_digest(path / "background-packs.jsonl"),
                    "replay_provenance": {"source": "fixture"},
                })
            legacy, streaming = root / "legacy", root / "streaming"
            subprocess.run([
                sys.executable, "-m", "exposurelab.alignment", "--prepared", *map(str, prepared),
                "--output", str(legacy), "--global-batch-packs", "4"],
                check=True, capture_output=True, text=True)
            align(prepared, streaming, batch=4, workers=2)
            for path in legacy.rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (streaming / path.relative_to(legacy)).read_bytes(),
                                     str(path.relative_to(legacy)))


if __name__ == "__main__":
    unittest.main()
