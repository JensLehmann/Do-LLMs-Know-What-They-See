import unittest

from analysis.pair_intervals import pair_interval, relation_balanced_mean


class PairIntervalTest(unittest.TestCase):
    def data(self):
        strata = {f"{relation}:{i}": (relation, i // 4)
                  for relation in ("a", "b") for i in range(8)}
        edges = [{"run": run, "comparison": "fact", "relation": relation,
                  "unit_a": f"{relation}:{left}", "unit_b": f"{relation}:{right}", "value": .6}
                 for run in range(3) for relation in ("a", "b")
                 for left in range(4) for right in range(4, 8)]
        return edges, strata

    def test_constant_preferences_have_zero_artificial_uncertainty(self):
        edges, strata = self.data()
        report = pair_interval(edges, strata, draws=100)
        self.assertAlmostEqual(report["estimate"], .6)
        for value in report["crossed_node_run_percentile_95"]:
            self.assertAlmostEqual(value, .6)
        self.assertEqual(report["discarded_zero_edge_draws"], 0)

    def test_shared_endpoints_receive_shared_weights_and_relations_equal_weight(self):
        edges = [
            {"unit_a": "a", "unit_b": "b", "relation": "r1", "value": 1.0},
            {"unit_a": "a", "unit_b": "c", "relation": "r1", "value": 0.0},
            {"unit_a": "d", "unit_b": "e", "relation": "r2", "value": .5},
        ]
        self.assertAlmostEqual(relation_balanced_mean(
            edges, {"a": 4, "b": 3, "c": 1, "d": 1, "e": 1}), .625)

    def test_repeated_directions_and_missing_relations_are_rejected(self):
        edges, strata = self.data()
        swapped = {**edges[0], "unit_a": edges[0]["unit_b"], "unit_b": edges[0]["unit_a"]}
        with self.assertRaises(ValueError):
            pair_interval(edges + [swapped], strata, draws=100)
        with self.assertRaises(ValueError):
            pair_interval([r for r in edges if not (r["run"] == 1 and r["relation"] == "b")],
                          strata, draws=100)

    def test_run_variation_survives_many_edges(self):
        edges, strata = self.data()
        for row in edges:
            row["value"] += .1 * (row["run"] - 1)
        report = pair_interval(edges, strata, draws=100)
        self.assertLess(report["crossed_node_run_percentile_95"][0], .6)
        self.assertGreater(report["crossed_node_run_percentile_95"][1], .6)


if __name__ == "__main__":
    unittest.main()
