import unittest

import numpy as np

from analysis.expanded_statistics import COEFFICIENTS, ScalarBootstrap, holm_family, summarize
from exposurelab.design import Design, Unit, assigned_cell


class ExpandedStatisticsTest(unittest.TestCase):
    def setUp(self):
        self.design = Design("fixture", 192, 20261026)
        self.units = [
            Unit(f"{r}-{cell}-{i}", r, "A B", ("C D", "E F", "G H", "I J"), 0, "test", cell)
            for r in ("author", "material") for cell in range(6) for i in range(4)
        ]
        self.engine = ScalarBootstrap(self.design, self.units, draws=200)

    def test_exact_cell_effects_survive_shared_stratified_resampling(self):
        values = np.array([
            [.2 * (m == 256) + {0: .1, 4: .2, 16: .5}[f]
             for m, f in [assigned_cell(self.design, u, run) for u in self.units]]
            for run in range(6)
        ])
        cells = self.engine.cells_for(values)
        for name, expected in (("entity", .2), ("fact", .3), ("high_minus_zero", .4)):
            point, draws, runs = self.engine.contrast(cells, COEFFICIENTS[name])
            self.assertAlmostEqual(point, expected)
            np.testing.assert_allclose(draws, expected, atol=1e-14)
            np.testing.assert_allclose(runs, expected, atol=1e-14)
        self.assertTrue(all(self.engine.weights[:, indices].sum(axis=1).tolist() ==
                            [len(indices)] * 200 for _, indices, _ in self.engine.groups))
        same = self.engine.difference(
            self.engine.contrast(cells, COEFFICIENTS["entity"]),
            self.engine.contrast(cells, COEFFICIENTS["entity"]))
        np.testing.assert_array_equal(same[1], np.zeros(200))

    def test_one_draw_matches_manual_relation_and_run_weighting(self):
        values = np.array([[((i * 7 + run * 3) % 19) / 19 for i in range(len(self.units))]
                           for run in range(6)])
        cells = self.engine.cells_for(values)
        _, draws, _ = self.engine.contrast(cells, COEFFICIENTS["entity"])
        run_results = []
        for run in range(6):
            relation_results = []
            for relation in self.engine.relations:
                result = 0.0
                for (m, f), coefficient in zip(self.engine.cells, COEFFICIENTS["entity"]):
                    if not coefficient:
                        continue
                    selected = [i for i, u in enumerate(self.units)
                                if u.relation == relation and assigned_cell(self.design, u, run) == (m, f)]
                    weights = self.engine.weights[0, selected]
                    result += coefficient * np.dot(weights, values[run, selected]) / weights.sum()
                relation_results.append(result)
            run_results.append(np.mean(relation_results))
        self.assertAlmostEqual(draws[0], np.dot(self.engine.run_weights[0], run_results), places=13)

    def test_missing_required_cell_is_not_silently_dropped_and_bounds_remain_defined(self):
        values = np.full((6, len(self.units)), .4)
        # Entire required cell in one relation/run unavailable.
        selected = [i for i, u in enumerate(self.units)
                    if u.relation == "author" and assigned_cell(self.design, u, 0) == (256, 16)]
        values[0, selected] = np.nan
        result = summarize(*self.engine.contrast(self.engine.cells_for(values), COEFFICIENTS["entity"]))
        self.assertEqual(result["status"], "incomplete_available_case_uncertainty")
        self.assertGreater(result["failed_draws"], 0)
        bounds = self.engine.bounds(
            self.engine.cells_for(np.nan_to_num(values, nan=0)),
            self.engine.cells_for(np.nan_to_num(values, nan=1)), COEFFICIENTS["entity"])
        self.assertEqual(bounds["lower"]["status"], "complete")
        self.assertLessEqual(bounds["lower"]["estimate"], 0)
        self.assertGreaterEqual(bounds["upper"]["estimate"], 0)
        self.assertEqual(holm_family({"a": result})["status"], "incomplete")

    def test_holm_adjusts_the_whole_family(self):
        results = {name: {"status": "complete", "approximate_two_sided_p": p}
                   for name, p in (("a", .01), ("b", .03), ("c", .2))}
        family = holm_family(results)
        self.assertEqual([family["tests"][x]["holm_p"] for x in "abc"], [.03, .06, .2])


if __name__ == "__main__":
    unittest.main()
