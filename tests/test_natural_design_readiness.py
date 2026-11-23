import math
from statistics import NormalDist
import unittest

from analysis.natural_design_readiness import block_geometry, equivalence_precision


class NaturalDesignReadinessTest(unittest.TestCase):
    def test_shared_blocks_reduce_information_not_candidate_count(self):
        geometry = block_geometry(["a", "b", "c"], {"a": "x", "b": "x", "c": "y"})
        self.assertEqual(geometry["block_sizes"], [1, 2])
        row = equivalence_precision([1, 2], .3, 1, .05, .05)
        self.assertAlmostEqual(row["working_effective_n"], 9 / 5)
        self.assertAlmostEqual(row["working_standard_error"], math.sqrt(.3 * 5 / 9))

    def test_independent_observations_ignore_partition(self):
        a = equivalence_precision([1] * 1000, .3, 0, .05, .05)
        b = equivalence_precision([200] * 5, .3, 0, .05, .05)
        self.assertEqual(a, b)
        z = NormalDist().inv_cdf(.95)
        expected = 2 * NormalDist().cdf(.05 / math.sqrt(.3 / 1000) - z) - 1
        self.assertAlmostEqual(a["normal_approximation_equivalence_power"], expected)
        self.assertAlmostEqual(a["central_interval_level"], .90)

    def test_perfectly_shared_duplicates_do_not_create_information(self):
        a = equivalence_precision([1] * 1000, .3, 1, .05, .05)
        b = equivalence_precision([4] * 1000, .3, 1, .05, .05)
        self.assertAlmostEqual(a["working_effective_n"], b["working_effective_n"])
        self.assertAlmostEqual(a["normal_approximation_equivalence_power"],
                               b["normal_approximation_equivalence_power"])

    def test_small_panel_cannot_pass_narrow_equivalence_in_working_model(self):
        row = equivalence_precision([1] * 49, .3, 0, .05, .05)
        self.assertEqual(row["normal_approximation_equivalence_power"], 0)
        adjusted = equivalence_precision([1] * 1000, .3, 0, .05, .0125)
        unadjusted = equivalence_precision([1] * 1000, .3, 0, .05, .05)
        self.assertLess(adjusted["normal_approximation_equivalence_power"],
                        unadjusted["normal_approximation_equivalence_power"])

    def test_impossible_inputs_rejected(self):
        for kwargs in ({"discordance": .01, "mean_difference": .02},
                       {"within_block_correlation": 1.1},
                       {"margin": 0}, {"alpha": .5},
                       {"mean_difference": float("nan")}):
            args = dict(discordance=.3, within_block_correlation=0, margin=.05, alpha=.05)
            args.update(kwargs)
            with self.assertRaises(ValueError):
                equivalence_precision([1] * 100, **args)
        with self.assertRaises(ValueError):
            block_geometry(["a", "a"], {"a": "x"})
        with self.assertRaises(ValueError):
            block_geometry(["a"], {})


if __name__ == "__main__":
    unittest.main()
