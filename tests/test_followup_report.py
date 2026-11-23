import unittest
from analysis.followup_report import interpret


class FollowupInterpretationTests(unittest.TestCase):
    def task(self, variant="option_name"):
        return {"variant": variant, "kind": "counting", "candidates": ["amber", "birch"],
                "options": {"A": "amber", "B": "birch"}, "reference": "amber"}

    def test_consistent_and_conflicting_labels(self):
        self.assertEqual(interpret("A: amber", self.task())["entity"], "amber")
        conflict = interpret("B: amber", self.task())
        self.assertIsNone(conflict["entity"])
        self.assertEqual(conflict["category"], "conflicting_code_and_name")

    def test_unseen_codes_do_not_identify_free_answers(self):
        self.assertIsNone(interpret("A", self.task("free_name"))["entity"])
        self.assertEqual(interpret("A", self.task())["entity"], "amber")
        self.assertIsNone(interpret("A: B", self.task())["entity"])

    def test_arbitrary_mentions_and_negations_not_credited(self):
        for response in ["Not amber", "It could be amber or birch", "The prompt says amber"]:
            self.assertIsNone(interpret(response, self.task())["entity"])

    def test_name_prefix_boundary(self):
        task = self.task("training_declarative_prefix")
        self.assertEqual(interpret("amber. Another sentence.", task)["entity"], "amber")
        self.assertIsNone(interpret("ambergris", task)["entity"])


if __name__ == "__main__":
    unittest.main()
