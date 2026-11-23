import unittest

from analysis.qwen_access_extension import accuracy_accounting, assignments, final_answer


class FinalAnswerTests(unittest.TestCase):
    def parse(self, ids, thinking=True, cap=4096):
        words = {1: "analysis says wrong B", 2: "</think>", 3: "A", 4: "B", 9: "<eos>"}
        return final_answer(ids, thinking=thinking, max_new_tokens=cap,
                            eos_ids={9}, close_think_id=2,
                            decode=lambda x: " ".join(words[i] for i in x))

    def test_only_final_answer_is_scored(self):
        self.assertEqual(self.parse([1, 2, 3, 9]),
                         {"status": "completed", "final_text": "A"})

    def test_no_reasoning_delimiter_is_malformed(self):
        self.assertEqual(self.parse([3, 9])["status"],
                         "missing_or_ambiguous_final_boundary")

    def test_repeated_final_delimiter_is_not_silently_repaired(self):
        self.assertEqual(self.parse([1, 2, 4, 2, 3, 9])["status"],
                         "missing_or_ambiguous_final_boundary")

    def test_truncation_is_not_wrong_or_invalid(self):
        out = self.parse([1, 1, 1], cap=3)
        self.assertEqual(out["status"], "truncated")
        self.assertIsNone(out["correct"])
        self.assertIsNone(out["final_text"])

    def test_cap_includes_partial_final_answer(self):
        self.assertEqual(self.parse([1, 2, 3], cap=3)["status"], "truncated")

    def test_eos_exactly_at_limit_is_completed(self):
        self.assertEqual(self.parse([1, 2, 3, 9], cap=4)["status"], "completed")

    def test_nonthinking_has_no_required_delimiter(self):
        self.assertEqual(self.parse([3, 9], thinking=False)["final_text"], "A")

    def test_nonthinking_unexpected_delimiter_is_not_accepted(self):
        self.assertEqual(self.parse([1, 2, 3, 9], thinking=False)["status"],
                         "unexpected_thinking_boundary")

    def test_interruption_is_execution_failure(self):
        self.assertEqual(self.parse([1])["status"], "execution_incomplete")

    def test_complete_case_accuracy_and_full_bounds_are_separate(self):
        got = accuracy_accounting([
            {"status": "completed", "correct": True},
            {"status": "completed", "correct": False},
            {"status": "truncated", "correct": None},
        ])
        self.assertEqual(got["completed_accuracy"], .5)
        self.assertEqual(got["confirmed_correct_fraction"], 1 / 3)
        self.assertEqual(got["truncation_bounds"], [1 / 3, 2 / 3])

    def test_all_truncated_keeps_unknown_accuracy(self):
        got = accuracy_accounting([{"status": "truncated", "correct": None}])
        self.assertIsNone(got["completed_accuracy"])
        self.assertEqual(got["truncation_bounds"], [0, 1])

    def test_execution_failure_cannot_enter_final_analysis(self):
        with self.assertRaises(ValueError):
            accuracy_accounting([{"status": "execution_incomplete"}])

    def test_counterbalancing_covers_every_cell(self):
        for base in range(6):
            cells = assignments(base)
            self.assertEqual(len({(v["entity_dose"], v["fact_dose"])
                                  for v in cells.values()}), 6)


if __name__ == "__main__":
    unittest.main()
