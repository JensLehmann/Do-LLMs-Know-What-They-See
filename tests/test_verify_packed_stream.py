import copy
from pathlib import Path
import tempfile
import unittest

from analysis.verify_packed_stream import unpack_checked, verify_stream
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.packing import pack_documents


class PackedStreamAuditTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"block_size": 8, "eos_id": 99, "pad_id": 0}
        self.record = {"passage_id": "p1", "mentions": ["entity"], "pair": None,
                       "fact": None, "band": 0}
        self.pack = next(pack_documents([
            {"token_ids": [11, 12, 99], "record": self.record},
            {"token_ids": [20, 21, 99], "record": None}], 8, 0))

    def test_independent_unpack_preserves_boundary_and_mask_semantics(self):
        self.assertEqual(unpack_checked(self.pack, self.manifest), [[11, 12, 99], [20, 21, 99]])
        for field, index, value in [
                ("labels", 0, 11), ("labels", 1, 13), ("document_ids", 3, 0),
                ("position_ids", 3, 3), ("input_ids", 2, 40),
                ("document_ids", 7, 0), ("labels", 7, 0)]:
            changed = copy.deepcopy(self.pack)
            changed[field][index] = value
            with self.subTest(field=field, index=index), self.assertRaises(ValueError):
                unpack_checked(changed, self.manifest)

    def fixture(self, root):
        raw, aligned = root / "raw", root / "aligned"
        passages = root / "passages.jsonl"
        write_jsonl(passages, [{**self.record, "text": "source"}])
        write_jsonl(raw / "packs.jsonl", [self.pack])
        replay_pack = next(pack_documents([{"token_ids": [20, 21, 99], "record": None}], 8, 0))
        write_jsonl(raw / "background-packs.jsonl", [replay_pack])
        manifest = {
            **self.manifest, "run": 0, "model": "fixture", "revision": "1", "packs": 1,
            "packs_sha256": file_digest(raw / "packs.jsonl"),
            "background_packs_sha256": file_digest(raw / "background-packs.jsonl"),
            "source_passages_sha256": file_digest(passages),
            "replay_tokens_per_experimental_token": 1,
            "expected_counts": {"entities": {"entity": 1}, "pairs": {}, "facts": {}, "passages": 1},
            "counts": {"experimental_tokens": 3, "experimental_passages": 1, "replay_tokens": 3,
                       "replay_presentations": 1, "replay_pool_chunks": 1},
        }
        atomic_json(raw / "manifest.json", manifest)
        addition = next(pack_documents([{"token_ids": [20, 99], "record": None}], 8, 0))
        write_jsonl(aligned / "packs.jsonl", [self.pack, addition])
        atomic_json(aligned / "manifest.json", {
            **manifest, "packs": 2, "packs_sha256": file_digest(aligned / "packs.jsonl"),
            "unaligned_manifest_sha256": digest(manifest),
            "requires_cross_run_token_budget_alignment": False,
            "alignment": {"total_packs": 2, "nonpadding_tokens": 8, "documents": 3,
                          "supervised_tokens": 5},
        })
        return raw, aligned, passages

    def test_source_schedule_and_alignment_additions_are_reconstructed(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, aligned, passages = self.fixture(Path(tmp))
            result = verify_stream(raw, aligned, passages, [[20, 21, 99]], lambda _: [11, 12, 99])
            self.assertEqual(result["counts"]["experimental_passages"], 1)
            self.assertEqual(result["added_alignment_tokens"], 2)
            self.assertEqual(result["aligned_totals"]["supervised_tokens"], 5)

    def test_wrong_source_tokens_fail_even_when_packed_file_hash_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, aligned, passages = self.fixture(Path(tmp))
            with self.assertRaises(ValueError):
                verify_stream(raw, aligned, passages, [[20, 21, 99]], lambda _: [11, 13, 99])

    def test_wrong_replay_order_fails_without_calling_preparer(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, aligned, passages = self.fixture(Path(tmp))
            with self.assertRaises(ValueError):
                verify_stream(raw, aligned, passages, [[21, 20, 99]], lambda _: [11, 12, 99])

    def test_alignment_text_cannot_be_replaced_by_arbitrary_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, aligned, passages = self.fixture(Path(tmp))
            packs = list(read_jsonl(aligned / "packs.jsonl"))
            packs[1]["input_ids"][0] = 50
            write_jsonl(aligned / "packs.jsonl", packs)
            manifest = read_json(aligned / "manifest.json")
            manifest["packs_sha256"] = file_digest(aligned / "packs.jsonl")
            atomic_json(aligned / "manifest.json", manifest)
            with self.assertRaises(ValueError):
                verify_stream(raw, aligned, passages, [[20, 21, 99]], lambda _: [11, 12, 99])

    def test_extra_or_reassigned_exposure_records_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, aligned, passages = self.fixture(Path(tmp))
            packs = list(read_jsonl(aligned / "packs.jsonl"))
            packs[1]["records"] = [self.record]
            write_jsonl(aligned / "packs.jsonl", packs)
            manifest = read_json(aligned / "manifest.json")
            manifest["packs_sha256"] = file_digest(aligned / "packs.jsonl")
            atomic_json(aligned / "manifest.json", manifest)
            with self.assertRaises(ValueError):
                verify_stream(raw, aligned, passages, [[20, 21, 99]], lambda _: [11, 12, 99])


if __name__ == "__main__":
    unittest.main()
