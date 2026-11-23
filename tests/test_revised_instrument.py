import unittest

from analysis.revised_instrument import choose_format, revised_tasks
from analysis.format_pilot import INSTRUCTIONS
from exposurelab.controls import frequency_controls, instruction_controls


class RevisedInstrumentTest(unittest.TestCase):
    def test_selection_uses_eligibility_not_best_accuracy(self):
        def summary(accuracy):
            return {key: {"n": 48, "valid_label_mean": 1, "correct_mean": accuracy}
                    for key in ("answer_choice", "exposure", "frequency_control",
                                "prospective", "truth")}
        report = {"variants": {key: summary(.91 if i == 0 else 1)
                               for i, key in enumerate(INSTRUCTIONS)}}
        self.assertEqual(choose_format(report), "letter_only")
        report["variants"]["letter_only"]["exposure"]["valid_label_mean"] = .90
        self.assertEqual(choose_format(report), "one_character")
        for values in report["variants"].values():
            values["frequency_control"]["correct_mean"] = .89
        with self.assertRaises(ValueError):
            choose_format(report)

    def test_stable_ids_meanings_and_unmodified_nonchoice_controls(self):
        original = frequency_controls(42)[:2] + instruction_controls(42)[:2]
        changed = revised_tasks(original, "letter_only")
        for old, new in zip(original, changed):
            for field in ("task_id", "unit_id", "reference", "correct", "options", "option_values"):
                self.assertEqual(old[field], new[field])
        self.assertEqual(original[2:], changed[2:])
        self.assertNotEqual(original[0]["prompt"], changed[0]["prompt"])


if __name__ == "__main__":
    unittest.main()
