from collections import Counter
import unittest

from exposurelab.controls import frequency_controls, instruction_controls


class ControlTests(unittest.TestCase):
    def test_count_answers_match_literal_presented_lists(self):
        rows = frequency_controls(17)
        self.assertEqual(len(rows), 48)
        for row in rows:
            listed = row["prompt"].split("List: [", 1)[1].split("]", 1)[0].split(", ")
            counts = Counter(listed)
            self.assertEqual(dict(counts), row["control_counts"])
            self.assertEqual(row["options"][row["correct"]], counts.most_common(1)[0][0])
        self.assertEqual(Counter(row["correct"] for row in rows), {"A": 24, "B": 24})

    def test_instruction_controls_are_reproducible_and_separate(self):
        rows = instruction_controls(17)
        self.assertEqual(rows, instruction_controls(17))
        self.assertEqual(len({row["task_id"] for row in rows}), 96)
        self.assertTrue(all(row["split"] == "control" and row["correct"] for row in rows))
        self.assertEqual(Counter(row["template"] for row in rows), dict.fromkeys(range(6), 16))


if __name__ == "__main__":
    unittest.main()
