import unittest

from exposurelab.alignment import (
    background_control, background_lengths, pack_totals, shared_targets, spread_masked_packs,
)
from exposurelab.packing import pack_documents


class AlignmentTests(unittest.TestCase):
    def test_tokens_and_loss_can_both_be_matched(self):
        totals = [(1000, 50), (900, 90), (4000, 40)]
        tokens, documents = shared_targets(totals, 64)
        for n, d in totals:
            lengths = background_lengths(tokens - n, documents - d, 64)
            self.assertEqual(len(lengths), documents - d)
            self.assertEqual(sum(lengths), tokens - n)
            self.assertTrue(all(2 <= length <= 64 for length in lengths))
            self.assertEqual(n - d + sum(length - 1 for length in lengths), tokens - documents)

    def test_alignment_preserves_every_source_pack_and_exposure(self):
        source = list(pack_documents(
            ({"token_ids": [1, 2, 3], "record": {"passage_id": str(i)}} for i in range(9)), 8, 0))
        aligned = spread_masked_packs(source, 8, 8, 0)
        self.assertEqual(len(aligned), 8)
        self.assertEqual([pack for pack in aligned if pack["nonpadding_tokens"]], source)
        self.assertEqual(pack_totals(source), pack_totals(aligned))
        self.assertEqual([r for pack in aligned for r in pack["records"]],
                         [{"passage_id": str(i)} for i in range(9)])
        self.assertTrue(all(pack_totals(aligned[i:i + 2])[0] > 0 for i in range(0, 8, 2)))

    def test_impossible_padding_does_not_drop_data(self):
        with self.assertRaises(ValueError):
            background_lengths(1, 1, 8)
        with self.assertRaises(ValueError):
            spread_masked_packs([{}], 0, 8, 0)

    def test_background_control_matches_all_loss_and_attention_positions(self):
        packs = list(pack_documents([
            {"token_ids": [10, 11, 12, 99], "record": {"passage_id": "one"}},
            {"token_ids": [20, 21, 99], "record": {"passage_id": "two"}},
        ], 8, 0))
        control = background_control(packs, [1, 2, 3, 4], 99)
        self.assertEqual(pack_totals(control), pack_totals(packs))
        self.assertEqual(control[0]["document_ids"], packs[0]["document_ids"])
        self.assertEqual(control[0]["position_ids"], packs[0]["position_ids"])
        self.assertEqual([i for i, v in enumerate(control[0]["labels"]) if v == -100],
                         [i for i, v in enumerate(packs[0]["labels"]) if v == -100])
        self.assertEqual(control[0]["records"], [])
        self.assertFalse(set(control[0]["input_ids"]) & {10, 11, 12, 20, 21})


if __name__ == "__main__":
    unittest.main()
