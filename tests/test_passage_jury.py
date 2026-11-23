from copy import deepcopy
import unittest

from natural.passage_jury import adjudication_prompt, panel_state
from tests.test_structured_passage_v4 import answer, item


class PassageJuryTests(unittest.TestCase):
    def records(self):
        return {m: {"status": "valid_judgment", "judgment": answer()} for m in "ABCD"}

    def test_incomplete_panel_is_never_reduced_to_smaller_consensus(self):
        records = self.records()
        records["B"] = {"status": "error_preserved_no_retry"}
        self.assertEqual(panel_state(item(), records, "AB")["status"], "incomplete_panel")
        with self.assertRaises(ValueError):
            adjudication_prompt(item(), records, "AB", 7)

    def test_added_dissent_is_preserved_even_with_three_to_one_majority(self):
        records = self.records()
        records["D"]["judgment"]["passage_evidence"]["label"] = "no_claim"
        self.assertEqual(panel_state(item(), records, "ABC")["status"], "unanimous")
        self.assertEqual(panel_state(item(), records, "ABCD")["status"], "categorical_disagreement")

    def test_explanatory_wording_is_not_a_vote_and_reversal_retains_identity(self):
        records = self.records()
        records["B"]["judgment"]["passage_evidence"]["rationale"] = "A second explanation."
        self.assertEqual(panel_state(item(), records, "AB")["status"], "unanimous")
        original = deepcopy(records)
        text, order = adjudication_prompt(item(), records, "ABCD", 8)
        reversed_text, reversed_order = adjudication_prompt(item(), records, "ABCD", 8, reverse=True)
        self.assertEqual(order[::-1], reversed_order)
        self.assertNotEqual(text, reversed_text)
        self.assertEqual(records, original)
        self.assertNotIn("gpt-6.1-sol", text)
        self.assertNotIn("claude-opus", text)


if __name__ == "__main__":
    unittest.main()
