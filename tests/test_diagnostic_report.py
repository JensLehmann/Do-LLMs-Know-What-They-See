import unittest

from analysis.diagnostic_report import gains_from_original, summarize_units


class DiagnosticReportTest(unittest.TestCase):
    def rows(self):
        return [{"unit_id": "u", "family": family, "template": template,
                 "candidate": candidate, "is_target": candidate == 2,
                 "log_probability": -1.0 if candidate == 2 else -2.0,
                 "mean_log_probability": -1.0}
                for family, count in (("training_assertion", 4), ("heldout_assertion", 2),
                                      ("answer_likelihood", 1))
                for template in range(count) for candidate in range(4)]

    def test_wordings_collapse_to_one_unit_and_ties_are_fractional(self):
        result = summarize_units(self.rows())
        self.assertEqual(set(result), {"u"})
        self.assertEqual(result["u"]["training_assertion_rank_accuracy_sum"], 1)
        self.assertEqual(result["u"]["heldout_assertion_rank_accuracy_mean"], .25)
        self.assertEqual(result["u"]["answer_likelihood_target_logp_sum"], -1)
        self.assertEqual(result["u"]["answer_likelihood_target_minus_mean_decoy_sum"], 1)
        self.assertEqual(result["u"]["answer_likelihood_target_minus_mean_decoy_mean"], 0)

    def test_missing_and_duplicated_candidates_fail(self):
        rows = self.rows()
        with self.assertRaises(ValueError):
            summarize_units(rows[:-1])
        with self.assertRaises(ValueError):
            summarize_units(rows + [rows[0]])
        with self.assertRaises(ValueError):
            summarize_units([r for r in rows if r["family"] != "answer_likelihood"])

    def test_shared_candidate_gain_cancels_but_target_specific_gain_does_not(self):
        original = summarize_units(self.rows())
        shared = [{**row, "log_probability": row["log_probability"] + .5}
                  for row in self.rows()]
        gains = gains_from_original(summarize_units(shared), original)["u"]
        self.assertEqual(gains["answer_likelihood_target_logp_sum_gain_from_original"], .5)
        self.assertEqual(
            gains["answer_likelihood_target_minus_mean_decoy_sum_gain_from_original"], 0)
        targeted = [{**row, "log_probability": row["log_probability"] + .5 * row["is_target"]}
                    for row in self.rows()]
        gains = gains_from_original(summarize_units(targeted), original)["u"]
        self.assertEqual(
            gains["answer_likelihood_target_minus_mean_decoy_sum_gain_from_original"], .5)

    def test_rank_change_uses_original_instead_of_calling_a_posttraining_gap_learning(self):
        rows = self.rows()
        before = [{**row, "log_probability": -3 if row["is_target"] else -2} for row in rows]
        gains = gains_from_original(summarize_units(rows), summarize_units(before))["u"]
        self.assertEqual(gains["answer_likelihood_rank_accuracy_sum_gain_from_original"], 1)
        with self.assertRaises(ValueError):
            gains_from_original(summarize_units(rows), {})
        with self.assertRaises(ValueError):
            gains_from_original(summarize_units(rows), {"u": {}})

    def test_nonfinite_likelihood_fails(self):
        rows = self.rows()
        rows[0]["log_probability"] = float("nan")
        with self.assertRaises(ValueError):
            summarize_units(rows)


if __name__ == "__main__":
    unittest.main()
