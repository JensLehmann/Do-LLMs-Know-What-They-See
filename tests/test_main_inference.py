from copy import deepcopy
import math
import unittest

from analysis.main_inference import (
    IncompleteBootstrap, TESTS, analysis_seed, graph_component,
    primary_decisions, scalar_component, summarize_bootstrap,
)


def component(name, estimate, *, amplitude=.005):
    _, _, _, _, draws, units = next(spec for spec in TESTS if spec[0] == name)
    seed = analysis_seed("h2_primary_refit" if name.startswith("readout_") else name)
    result = summarize_bootstrap(
        name, {i: estimate for i in range(6)},
        [estimate - amplitude, estimate + amplitude] * (draws // 2),
        draws=draws, unit_count=units, seed=seed)
    if name.startswith("readout_"):
        result["full_pipeline_refit"] = True
    else:
        result["relations"] = 8
    return result


def strong_family():
    return {name: component(name, value) for name, value in {
        "scalar_entity": .2, "scalar_fact": 0, "pair_entity": .7, "pair_fact": .5,
        "readout_minus_verbal": .2, "readout_minus_likelihood": .2,
    }.items()}


class MainInferenceTests(unittest.TestCase):
    def test_strong_complete_family_passes_and_equivalence_uses_worse_tail(self):
        result = primary_decisions(strong_family())
        self.assertTrue(result["h1_joint_rule"])
        self.assertTrue(result["h2_readout_over_reports_and_likelihood_rule"])
        for row in result["decisions"]:
            self.assertEqual(row["reference_df"], 5)
            self.assertGreaterEqual(row["holm_p"], row["raw_p"])
            if row["test"] == "equivalence":
                self.assertEqual(row["raw_p"], max(row["component_p_values"]))
        family = strong_family()
        family["scalar_fact"] = component("scalar_fact", .06)
        result = primary_decisions(family)
        row = next(row for row in result["decisions"] if row["name"] == "scalar_fact")
        self.assertGreater(row["raw_p"], .5)
        self.assertFalse(result["h1_joint_rule"])
        self.assertTrue(result["h2_readout_over_reports_rule"])

    def test_null_boundary_has_half_p_and_holm_adjusts_the_full_six_tests(self):
        family = {name: component(name, upper if upper is not None else lower)
                  for name, _, lower, upper, _, _ in TESTS}
        # t(5)'s tabulated 97.5th percentile makes this one-sided p exactly .025.
        target_se = (.2 - .05) / 2.5705818366147395
        amplitude = target_se / math.sqrt((1000 / 999) * (6 / 5))
        family["readout_minus_verbal"] = component("readout_minus_verbal", .2, amplitude=amplitude)
        result = primary_decisions(family)
        by_name = {row["name"]: row for row in result["decisions"]}
        self.assertAlmostEqual(by_name["scalar_entity"]["raw_p"], .5)
        self.assertAlmostEqual(by_name["scalar_fact"]["raw_p"], .5)
        self.assertAlmostEqual(by_name["readout_minus_verbal"]["raw_p"], .025, places=10)
        self.assertAlmostEqual(by_name["readout_minus_verbal"]["holm_p"], .15, places=9)
        self.assertFalse(result["h2_readout_over_reports_rule"])

    def test_missing_draws_runs_refits_or_components_cannot_form_a_primary_result(self):
        for error in ("component", "draw", "run", "refit", "discarded"):
            family = strong_family()
            if error == "component":
                del family["scalar_fact"]
            elif error == "draw":
                family["pair_entity"]["bootstrap_estimates"].pop()
            elif error == "run":
                del family["scalar_entity"]["run_estimates"][5]
            elif error == "refit":
                family["readout_minus_verbal"]["full_pipeline_refit"] = False
            else:
                family["pair_fact"]["discarded_draws"] = 1
            with self.assertRaises(ValueError, msg=error):
                primary_decisions(family)

    def test_degenerate_standard_error_is_incomplete_and_intervals_are_not_clipped(self):
        family = strong_family()
        family["scalar_fact"] = component("scalar_fact", 0, amplitude=0)
        with self.assertRaises(IncompleteBootstrap):
            primary_decisions(family)
        family = strong_family()
        row = family["pair_entity"]
        row.update(run_estimates={i: .98 for i in range(6)}, estimate=.98,
                   bootstrap_estimates=[0., 1.] * 2500)
        result = primary_decisions(family)
        interval = next(row["centered_t_95"] for row in result["decisions"] if row["name"] == "pair_entity")
        self.assertGreater(interval[1], 1)

    def test_empty_graph_draw_fails_instead_of_being_replaced(self):
        strata = {uid: ("test", "r", 0) for uid in ("a", "b", "c", "d")}
        edges = [
            {"run": run, "unit_a": "a", "unit_b": "b", "relation": "r", "split": "test",
             "comparison": "entity", "entity_doses": [64, 256], "fact_doses": [4, 4], "value": .6}
            for run in range(6)]
        # Seed 0's first within-stratum draw omits a, leaving no weighted edge.
        with self.assertRaisesRegex(IncompleteBootstrap, "draw 0.*no replacement"):
            graph_component(edges, strata, "entity", draws=100, seed=0)
        invalid = deepcopy(edges)
        invalid[0]["fact_doses"] = [0, 0]
        with self.assertRaisesRegex(ValueError, "zero-dose"):
            graph_component(invalid, strata, "entity", draws=100)

    def test_scalar_primary_contrasts_ignore_zero_cells_and_preserve_the_common_frame(self):
        cells = [(64, 0), (256, 0), (64, 4), (64, 16), (256, 4), (256, 16)]
        values = [.99, .01, .2, .25, .35, .4]
        strata = {str(i): ("test", "r", i) for i in range(6)}
        rows = [{"run": run, "unit_id": str(i), "split": "test", "relation": "r",
                 "cell": cell, "value": value}
                for run in range(6) for i, (cell, value) in enumerate(zip(cells, values))]
        self.assertAlmostEqual(scalar_component(rows, strata, "entity", draws=100)["estimate"], .15)
        self.assertAlmostEqual(scalar_component(rows, strata, "fact", draws=100)["estimate"], .05)
        with self.assertRaisesRegex(ValueError, "complete common"):
            scalar_component(rows[:-1], strata, "entity", draws=100)


if __name__ == "__main__":
    unittest.main()
