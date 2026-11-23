from itertools import combinations, product
from math import comb
import unittest

from natural.audit_bounds import finite_count_interval, two_phase_bounds


class AuditBoundsTests(unittest.TestCase):
    def test_interval_has_exact_design_coverage_for_every_small_population(self):
        for population in range(1, 17):
            for sample in range(population + 1):
                for total_positive in range(population + 1):
                    missed = 0
                    for observed in range(max(0, sample - population + total_positive),
                                          min(sample, total_positive) + 1):
                        lower, upper = finite_count_interval(
                            population, sample, observed, tail_error="0.05")
                        if not lower <= total_positive <= upper:
                            missed += comb(total_positive, observed) * comb(
                                population - total_positive, sample - observed)
                    self.assertLessEqual(missed * 10, comb(population, sample))

    def test_two_phase_coverage_with_label_correlated_model_partitions(self):
        # Enumerate both random sampling phases for every fixed binary label
        # assignment. The model partition is informative for some assignments.
        population, sample, alpha = 6, 4, 0.4
        first_draws = list(combinations(range(population), sample))
        for labels in product((0, 1), repeat=population):
            coverage = 0.0
            for first in first_draws:
                partitions = [[i for i in first if (i < 3) == category]
                              for category in (True, False)]
                second_draws = [list(combinations(g, max(1, len(g) - 1)))
                                for g in partitions]
                for second in product(*second_draws):
                    groups = []
                    for index, (group, drawn) in enumerate(zip(partitions, second)):
                        positive = sum(labels[i] for i in drawn)
                        groups.append({"id": index, "population": len(group),
                                       "sampled": len(drawn), "positive": positive,
                                       "negative": len(drawn) - positive})
                    result = two_phase_bounds([{
                        "id": "all", "population": population,
                        "selected": sample, "groups": groups,
                    }], alpha=alpha)
                    lo, hi = result["positive_count_bounds"]
                    probability = 1 / len(first_draws)
                    for draws in second_draws:
                        probability /= len(draws)
                    if lo <= sum(labels) <= hi:
                        coverage += probability
            self.assertGreaterEqual(coverage + 1e-12, 1 - alpha)

    def test_census_is_exact_but_unresolved_labels_remain_unknown(self):
        row = {"id": "one", "population": 10, "selected": 10, "groups": [
            {"id": "review", "population": 10, "sampled": 10,
             "positive": 7, "negative": 1}]}
        self.assertEqual(two_phase_bounds([row])["positive_count_bounds"], [7, 9])
        row["groups"][0]["negative"] = 3
        self.assertEqual(two_phase_bounds([row])["positive_rate_bounds"], [0.7, 0.7])

    def test_unreviewed_and_unsampled_strata_cannot_disappear(self):
        result = two_phase_bounds([
            {"id": "unreviewed", "population": 100, "selected": 20,
             "groups": [{"id": "agreement", "population": 20, "sampled": 0,
                         "positive": 0, "negative": 0}]},
            {"id": "unsampled", "population": 100, "selected": 0, "groups": []},
        ])
        self.assertEqual(result["positive_rate_bounds"], [0.0, 1.0])

    def test_no_error_does_not_mean_no_population_error(self):
        # Previously recorded one-sided 95% finite-frame example.
        self.assertEqual(
            finite_count_interval(400, 40, 0, tail_error="0.05")[1], 27)

    def test_bad_counts_or_incomplete_group_partition_fail(self):
        row = {"id": "one", "population": 100, "selected": 20, "groups": [
            {"id": "review", "population": 19, "sampled": 10,
             "positive": 10, "negative": 0}]}
        with self.assertRaisesRegex(ValueError, "partition"):
            two_phase_bounds([row])
        row["groups"][0]["population"] = 20
        row["groups"][0]["negative"] = 1
        with self.assertRaises(ValueError):
            two_phase_bounds([row])
        with self.assertRaises(ValueError):
            finite_count_interval(100, True, 0, tail_error=.05)


if __name__ == "__main__":
    unittest.main()
