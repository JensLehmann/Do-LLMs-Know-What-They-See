import math
import unittest

from analysis.option_spelling import spelling_policies, summarize


class Tokenizer:
    def encode(self, value, add_special_tokens=False):
        return {"A": [1], " A": [2], "B": [3], " B": [4]}[value]


class OptionSpellingTest(unittest.TestCase):
    def fixture(self):
        task = {"options": {"A": "", "B": ""}, "option_values": {"A": 1.0, "B": 0.0}}
        combined = {"A": math.log(.81), "B": math.log(.16)}
        details = {
            "A": [{"token_ids": [1], "log_probability": math.log(.01)},
                  {"token_ids": [2], "log_probability": math.log(.8)}],
            "B": [{"token_ids": [3], "log_probability": math.log(.15)},
                  {"token_ids": [4], "log_probability": math.log(.01)}],
        }
        return task, combined, details

    def test_policy_decomposition_and_summary_do_not_hide_mass(self):
        policies = spelling_policies(Tokenizer(), *self.fixture())
        self.assertAlmostEqual(policies["bare"]["option_prefix_mass"], .16)
        self.assertAlmostEqual(policies["single_space"]["option_prefix_mass"], .81)
        self.assertAlmostEqual(policies["bare_or_space"]["option_prefix_mass"], .97)
        self.assertEqual(policies["bare"]["top_labels"], ["B"])
        self.assertEqual(policies["bare_or_space"]["top_labels"], ["A"])
        rows = [{"task_id": "t1", "format_variant": "v", "task": "exposure",
                 "generated_field": "A", "policies": policies}]
        report = summarize(rows)["v"]["exposure"]
        self.assertEqual(report["bare_vs_combined_top_set_disagreement"], 1)
        self.assertEqual(report["policies"]["bare"]["unique_top_matches_generated_field"], 0)
        self.assertEqual(report["policies"]["bare_or_space"]["unique_top_matches_generated_field"], 1)
        self.assertAlmostEqual(report["combined_minus_bare_expected_score"]["mean"],
                               .81 / .97 - .01 / .16)
        with self.assertRaises(ValueError):
            summarize(rows * 2)

    def test_invalid_mass_and_duplicate_spelling_are_rejected(self):
        task, combined, details = self.fixture()
        with self.assertRaises(ValueError):
            spelling_policies(Tokenizer(), task, {"A": math.log(.9), "B": math.log(.9)}, details)
        details["A"].append(details["A"][0])
        with self.assertRaises(ValueError):
            spelling_policies(Tokenizer(), task, combined, details)


if __name__ == "__main__":
    unittest.main()
