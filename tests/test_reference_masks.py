import copy
import unittest

from analysis.reference_masks import classify_replay, independent_mask
from exposurelab.packing import pack_documents
from exposurelab.retention import replay_target_mask


class ReferenceMaskClassificationTests(unittest.TestCase):
    def setUp(self):
        self.pack = next(pack_documents([
            {"token_ids": [1, 2, 9], "record": {"passage_id": "a"}},
            {"token_ids": [3, 4, 5, 9], "record": None},
            {"token_ids": [6, 7, 9], "record": {"passage_id": "b"}},
        ], 12, 0))
        self.passages = {"a": (1, 2, 9), "b": (6, 7, 9)}
        self.tokens = set(self.passages.values())

    def test_every_experimental_document_is_excluded_and_replay_is_retained(self):
        before = copy.deepcopy(self.pack)
        spans, used = classify_replay(self.pack, self.passages, self.tokens)
        self.assertEqual(spans, [[3, 7]])
        self.assertEqual(used, ["a", "b"])
        mask = replay_target_mask(self.pack, spans)
        self.assertEqual(mask, independent_mask(self.pack, self.tokens))
        self.assertEqual([i for i, value in enumerate(mask) if value], [4, 5, 6])
        self.assertEqual(self.pack, before)

    def test_missing_or_reordered_passage_identity_is_an_error(self):
        for records in [[], list(reversed(self.pack["records"])),
                        self.pack["records"] + [{"passage_id": "extra"}]]:
            with self.assertRaises(ValueError):
                classify_replay({**self.pack, "records": records}, self.passages, self.tokens)

    def test_fully_masked_alignment_pack_has_no_reference_targets(self):
        pack = {
            "input_ids": [0] * 12, "document_ids": [-1] * 12,
            "position_ids": [0] * 12, "labels": [-100] * 12, "records": [],
        }
        spans, used = classify_replay(pack, self.passages, self.tokens)
        self.assertEqual((spans, used), ([], []))
        self.assertEqual(independent_mask(pack, self.tokens), [False] * 12)


if __name__ == "__main__":
    unittest.main()
