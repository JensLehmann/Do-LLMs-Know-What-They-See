import unittest

from analysis.development_followup import parse_probability, probability_prompt


class ProbabilityTest(unittest.TestCase):
    def test_numeric_probability_does_not_extract_or_clip(self):
        for text, expected in (("0", 0.0), ("100", 1.0), (" 75.5% ", .755), ("50", .5)):
            self.assertEqual(parse_probability(text), expected)
        for text in ("101", "-1", "likely 90", "90 or 50", "0.5 chance", "NaN", "A"):
            self.assertIsNone(parse_probability(text))
        prompt = probability_prompt("Who wrote Example Chronicle?")
        self.assertNotIn("familiar", prompt)
        self.assertIn("Without answering", prompt)


if __name__ == "__main__":
    unittest.main()
