import copy
import unittest

from analysis.coherent_background import replace_pack
from analysis.reference_control_masks import paired_mask
from analysis.reference_masks import classify_replay
from exposurelab.packing import pack_documents
from exposurelab.retention import replay_target_mask


class ReferenceControlMaskTests(unittest.TestCase):
    def setUp(self):
        self.original = next(pack_documents([
            {"token_ids": [1, 2, 9], "record": {"passage_id": "a"}},
            {"token_ids": [3, 4, 5, 9], "record": None},
            {"token_ids": [6, 7, 9], "record": {"passage_id": "b"}},
        ], 12, 0))
        passages = {"a": (1, 2, 9), "b": (6, 7, 9)}
        spans, _ = classify_replay(self.original, passages, set(passages.values()))
        mask = replay_target_mask(self.original, spans)
        self.row = {"replay_spans": spans, "reference_tokens": sum(mask[1:]),
                    "nll_tokens": sum(x != -100 for x in self.original["labels"][1:])}
        self.control, self.replacements, _ = replace_pack(
            self.original, passages, set(passages.values()),
            lambda _: {"token_ids": [20, 21, 9], "donor_id": "donor"})

    def test_only_original_replay_is_regularized_after_replacement(self):
        mask = paired_mask(self.original, self.control, self.row, self.replacements)
        self.assertEqual([i for i, use in enumerate(mask) if use], [4, 5, 6])

    def test_changed_replay_and_loss_or_attention_masks_are_rejected(self):
        for field, position, value in [
                ("input_ids", 4, 99), ("labels", 4, 99),
                ("labels", 1, -100), ("position_ids", 1, 0),
                ("document_ids", 1, 99), ("input_ids", 11, 2)]:
            control = copy.deepcopy(self.control)
            control[field][position] = value
            with self.subTest(field=field, position=position), self.assertRaises(ValueError):
                paired_mask(self.original, control, self.row, self.replacements)

    def test_missing_reordered_or_extra_replacement_slots_are_rejected(self):
        for replacements in [self.replacements[:1], list(reversed(self.replacements)),
                             self.replacements + [self.replacements[0]]]:
            with self.assertRaises(ValueError):
                paired_mask(self.original, self.control, self.row, replacements)

    def test_regularizing_donors_would_change_the_matched_objective(self):
        row = {**self.row, "replay_spans": [[0, 3], [3, 7], [7, 10]]}
        with self.assertRaises(ValueError):
            paired_mask(self.original, self.control, row, self.replacements)

    def test_fully_masked_alignment_pack_remains_empty(self):
        pack = {"input_ids": [0] * 4, "labels": [-100] * 4, "document_ids": [-1] * 4,
                "position_ids": [0] * 4, "nonpadding_tokens": 0, "records": []}
        row = {"replay_spans": [], "reference_tokens": 0, "nll_tokens": 0}
        self.assertEqual(paired_mask(pack, pack, row, []), [False] * 4)


if __name__ == "__main__":
    unittest.main()
