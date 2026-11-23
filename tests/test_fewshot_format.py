from collections import Counter
import unittest

from analysis.fewshot_format import build_tasks, examples


class FewshotFormatTest(unittest.TestCase):
    def test_demonstrations_correct_balanced_and_task_labels_unused(self):
        demos = examples()
        for n in (2, 4):
            self.assertEqual(Counter(row["correct"] for row in demos[:n]),
                             Counter({"A": n // 2, "B": n // 2}))
        for row in demos:
            self.assertEqual(row["correct"],
                             max(row["options"], key=lambda key: row["counts"][row["options"][key]]))
        task = {"task_id": "fixture", "format_variant": "one_character",
                "task": "truth", "prompt": "Independent target question",
                "options": {"A": "yes", "B": "no"}, "correct": "A", "unit_id": "unit"}
        before = build_tasks([task])
        after = build_tasks([{**task, "correct": "B"}])
        self.assertEqual([r["prompt"] for r in before], [r["prompt"] for r in after])
        self.assertTrue(all(r["prompt"].endswith(task["prompt"]) for r in before))
        self.assertTrue(all(r["options"] == task["options"] and r["unit_id"] == task["unit_id"]
                            for r in before))


if __name__ == "__main__":
    unittest.main()
