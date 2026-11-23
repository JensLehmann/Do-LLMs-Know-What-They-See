from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb
import unittest

from natural.audit_bounds import finite_count_interval, nested_srs_bounds


class NestedAuditBoundsTests(unittest.TestCase):
    def test_nested_subsets_are_uniform_and_intervals_cover_fixed_labels(self):
        # Enumerate the actual two-stage draw, not merely its claimed formula.
        for population in range(1, 7):
            for phase_one in range(1, population + 1):
                for sampled in range(phase_one + 1):
                    counts = Counter()
                    for first in combinations(range(population), phase_one):
                        counts.update(combinations(first, sampled))
                    self.assertEqual(len(counts), comb(population, sampled))
                    self.assertEqual(len(set(counts.values())), 1)
                    for true_positives in range(population + 1):
                        covered = 0
                        for subset, multiplicity in counts.items():
                            observed = sum(i < true_positives for i in subset)
                            bounds = nested_srs_bounds(
                                population, phase_one, sampled, observed, sampled - observed)
                            lo, hi = bounds["positive_count_bounds"]
                            if lo <= true_positives <= hi:
                                covered += multiplicity
                        self.assertGreaterEqual(
                            Fraction(covered, sum(counts.values())), Fraction(95, 100))

    def test_unused_phase_one_labels_do_not_add_uncertainty(self):
        expected = finite_count_interval(4000, 40, 40, tail_error=.025)
        for phase_one in (40, 400, 4000):
            result = nested_srs_bounds(4000, phase_one, 40, 40, 0)
            self.assertEqual(result["positive_count_bounds"], list(expected))

    def test_unknowns_remain_unknown(self):
        result = nested_srs_bounds(8, 8, 8, 3, 2)
        self.assertEqual(result["positive_count_bounds"], [3, 6])
        self.assertEqual(result["unresolved_or_missing_sampled_labels"], 3)
        self.assertEqual(nested_srs_bounds(8, 4, 0, 0, 0)["positive_count_bounds"], [0, 8])

    def test_invalid_sizes_are_rejected(self):
        for args in ((0, 0, 0, 0, 0), (8, 9, 4, 2, 2),
                     (8, 4, 5, 2, 2), (8, 4, 4, 3, 2), (8, 4, 4, True, 0)):
            with self.assertRaises(ValueError):
                nested_srs_bounds(*args)


if __name__ == "__main__":
    unittest.main()
