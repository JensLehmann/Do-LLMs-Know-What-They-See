"""Scientific edge cases for the post-analysis concordance calculation."""
import unittest

import numpy as np

from analysis.within_cell_discrimination import pair_kernels, rank_auc


class ConcordanceTests(unittest.TestCase):
    def test_ties_missing_and_single_class(self):
        y = np.array([1, 1, 0, 0])
        score = np.array([0.0, np.nan, 0.0, 0.0])
        concordance, observed, ties, eligible = pair_kernels(y, score)
        self.assertEqual(eligible.sum(), 4)
        self.assertEqual(observed.sum(), 2)
        self.assertEqual(ties.sum(), 2)
        self.assertEqual(concordance.sum() / observed.sum(), 0.5)
        self.assertEqual(rank_auc(y, score), 0.5)
        self.assertIsNone(rank_auc([1, 1], [0, 1]))

    def test_matching_removes_between_stratum_concordance(self):
        # Scores separate easy from hard strata, yet are constant within each.
        groups = [
            (np.array([1, 1, 1, 0]), np.full(4, 0.9)),
            (np.array([1, 0, 0, 0]), np.full(4, 0.1)),
        ]
        totals = np.zeros(2)
        for y, score in groups:
            kernels = pair_kernels(y, score)
            totals += [kernels[0].sum(), kernels[1].sum()]
        self.assertEqual(totals[0] / totals[1], 0.5)
        self.assertEqual(rank_auc(np.concatenate([g[0] for g in groups]),
                                  np.concatenate([g[1] for g in groups])), 0.75)

    def test_bootstrap_multiplicity_matches_expanded_sample(self):
        y = np.array([1, 0, 1, 0])
        score = np.array([0.1, 0.1, 0.8, 0.4])
        weights = np.array([2, 3, 1, 0])
        concordance, observed, _, _ = pair_kernels(y, score)
        weighted = (weights @ concordance @ weights) / (weights @ observed @ weights)
        repeated = np.repeat(np.arange(len(y)), weights)
        self.assertAlmostEqual(weighted, rank_auc(y[repeated], score[repeated]))

    def test_rank_and_pair_agree_with_inverted_scores(self):
        y, score = np.array([1, 0, 1, 0]), np.array([0.1, 0.4, 0.2, 0.3])
        kernels = pair_kernels(y, score)
        self.assertEqual(kernels[0].sum(), 0)
        self.assertEqual(rank_auc(y, score), 0)
        self.assertEqual(rank_auc(y, -score), 1)


if __name__ == "__main__":
    unittest.main()
