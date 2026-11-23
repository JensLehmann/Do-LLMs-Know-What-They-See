from copy import deepcopy
import unittest

from analysis.retention_intervals import MODELS, retention_intervals


def fixture():
    counts = [1, 2, 3, 2]
    values = {
        "strict_prompt": [1, 0, 0, 1], "strict_instruction": [1, 1, 0, 2],
        "loose_prompt": [1, 1, 0, 1], "loose_instruction": [1, 2, 1, 2],
        "capped": [0, 1, 0, 0],
    }
    return list(range(4)), counts, {name: deepcopy(values) for name in MODELS}


class RetentionIntervalTests(unittest.TestCase):
    def test_shared_baselines_cancel_and_instruction_counts_are_not_prompt_means(self):
        ids, counts, panels = fixture()
        result = retention_intervals(ids, counts, panels, benchmark="ifeval", draws=100)
        point = result["point_metrics"]["run-00"]
        self.assertEqual(point["strict_prompt_accuracy"], .5)
        self.assertEqual(point["strict_instruction_accuracy"], .5)
        self.assertEqual(point["loose_prompt_accuracy"], .75)
        self.assertEqual(point["loose_instruction_accuracy"], .75)
        for name, report in result["treatment_results"].items():
            if name.startswith("minus_"):
                self.assertEqual(report["estimate"], 0)
                self.assertEqual(report["bootstrap_estimates"], [0.] * 100)
        self.assertEqual(result["independent_original_checkpoints"], 1)
        self.assertNotIn("reference_df", result["fixed_checkpoint_results"]["control_minus_original/strict_prompt_accuracy"])

    def test_capped_prompts_remain_in_outcomes_and_resampling(self):
        ids, counts, panels = fixture()
        result = retention_intervals(ids, counts, panels, benchmark="ifbench", draws=100)
        self.assertEqual(result["prompts"], 4)
        self.assertEqual(result["point_metrics"]["original"]["token_limit_fraction"], .25)
        self.assertTrue(any(value != .25 for value in
                            result["fixed_checkpoint_results"]["original/token_limit_fraction"]["bootstrap_estimates"]))

    def test_incomplete_or_inconsistent_score_frames_are_rejected(self):
        ids, counts, panels = fixture()
        del panels["run-05"]
        with self.assertRaises(ValueError):
            retention_intervals(ids, counts, panels, benchmark="ifeval", draws=100)
        ids, counts, panels = fixture()
        panels["run-00"]["strict_prompt"][1] = 1
        with self.assertRaises(ValueError):
            retention_intervals(ids, counts, panels, benchmark="ifeval", draws=100)
        ids, counts, panels = fixture()
        panels["run-00"]["capped"].pop()
        with self.assertRaises(ValueError):
            retention_intervals(ids, counts, panels, benchmark="ifeval", draws=100)


if __name__ == "__main__":
    unittest.main()
