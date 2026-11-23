from collections import Counter
import unittest

from exposurelab.prepare import interleave_replay


class ReplayPreparationTest(unittest.TestCase):
    def rows(self):
        return [
            {"text": "abc", "passage_id": "p0", "mentions": ["e0"], "pair": None,
             "fact": None, "band": 0},
            {"text": "defgh", "passage_id": "p1", "mentions": ["e1"], "pair": "p",
             "fact": "f", "band": 1},
        ]

    def test_ratio_changes_replay_without_repeating_or_rewriting_exposures(self):
        replay = [[50, 51, 99], [60, 61, 62, 99]]
        for ratio in (1, 4):
            counts = Counter()
            output = list(interleave_replay(self.rows(), replay, lambda s: list(map(ord, s)),
                                            99, 16, ratio, counts))
            experimental = [r for r in output if r["record"] is not None]
            self.assertEqual([r["record"]["passage_id"] for r in experimental], ["p0", "p1"])
            self.assertEqual([r["token_ids"] for r in experimental],
                             [[97, 98, 99, 99], [100, 101, 102, 103, 104, 99]])
            self.assertEqual(counts["experimental_tokens"], 10)
            self.assertEqual(counts["experimental_passages"], 2)
            presented = [r["token_ids"] for r in output if r["record"] is None]
            self.assertEqual(presented, [replay[i % 2] for i in range(len(presented))])
            self.assertGreaterEqual(counts["replay_tokens"], ratio * 10)
            self.assertLess(counts["replay_tokens"], ratio * 10 + max(map(len, replay)))
            self.assertEqual(counts["replay_presentations"], len(presented))

    def test_default_ratio_retains_the_existing_document_schedule(self):
        counts = Counter()
        output = list(interleave_replay(self.rows(), [[80, 81, 82, 99]],
                                       lambda s: list(map(ord, s)), 99, 16, 1, counts))
        self.assertEqual([r["record"]["passage_id"] if r["record"] else None for r in output],
                         ["p0", None, "p1", None, None])

    def test_bad_ratio_empty_replay_and_truncated_passages_fail(self):
        for ratio in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                list(interleave_replay(self.rows(), [[99]], list, 99, 16, ratio, Counter()))
        with self.assertRaises(ValueError):
            list(interleave_replay(self.rows(), [], list, 99, 16, 1, Counter()))
        with self.assertRaisesRegex(ValueError, "truncated"):
            list(interleave_replay(self.rows(), [[99]], list, 99, 2, 1, Counter()))


if __name__ == "__main__":
    unittest.main()
