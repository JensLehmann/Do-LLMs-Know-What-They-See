import unittest

from analysis.pair_calibration import coefficients
from analysis.pair_intervals import pair_interval


class PairCalibrationTest(unittest.TestCase):
    def test_fast_coefficients_reproduce_reference_interval(self):
        import numpy as np
        strata = {f"{relation}:{i}": (relation, i // 4)
                  for relation in ("a", "b") for i in range(8)}
        edges = [
            {"run": run, "comparison": "fact", "relation": relation,
             "unit_a": f"{relation}:{left}", "unit_b": f"{relation}:{right}",
             "value": .3 + .02 * run + .01 * left + .03 * right}
            for run in range(3) for relation in ("a", "b")
            for left in range(4) for right in range(4, 8)
        ]
        reference = pair_interval(edges, strata, draws=100, seed=42)
        weights, per_run, discarded, _, _ = coefficients(edges, strata, 100, 42)
        values = np.array([row["value"] for row in edges])
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_allclose(per_run.sum(axis=1), 1)
        np.testing.assert_allclose(np.quantile(weights @ values, [.025, .975]),
                                   reference["crossed_node_run_percentile_95"], atol=1e-12)
        self.assertAlmostEqual(float((per_run @ values).mean()), reference["estimate"])
        self.assertEqual(discarded, reference["discarded_zero_edge_draws"])


if __name__ == "__main__":
    unittest.main()
