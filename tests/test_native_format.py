import unittest

from natural.instrument import choose_distractors, natural_tasks
from natural.native_format import native_task
from tests.test_natural_instrument import pool, unit


class NativeFormatTest(unittest.TestCase):
    def test_task_identity_values_and_historical_question_are_unchanged(self):
        u = unit()
        tasks, _ = natural_tasks(u, choose_distractors(u, pool(), 7), 7)
        for original in tasks:
            native = native_task(original)
            for key in ("task_id", "unit_id", "options", "option_values", "reference_time", "temporal_scope"):
                self.assertEqual(native[key], original[key])
            self.assertNotIn("Answer: A", native["prompt"])
            self.assertNotIn("Answer: Mirel Voss", native["prompt"])
            self.assertIn("Reference time:", native["prompt"])
            if original["task"] in {"answer_free", "prospective", "abstention"}:
                self.assertNotIn("Oldtown", native["prompt"])
                self.assertIn(u["question"], native["prompt"])
            self.assertFalse(native["prompt"].endswith("Answer:"))


if __name__ == "__main__":
    unittest.main()
