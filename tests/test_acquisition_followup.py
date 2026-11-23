import unittest
from collections import Counter

from analysis.acquisition_followup import counting_items, format_tasks, recover_entity


class AcquisitionFollowupTests(unittest.TestCase):
    def test_counting_balance_and_reference(self):
        items = counting_items(20261029)
        self.assertEqual(len(items), 384)
        self.assertEqual(len({x["question"] for x in items}), 384)
        self.assertEqual(set(Counter((x["stratum"], x["correct_code"]) for x in items).values()), {64})
        for item in items:
            self.assertEqual(max(item["counts"], key=item["counts"].get), item["reference"])
            self.assertEqual(item["options"][item["correct_code"]], item["reference"])

    def test_only_explicit_mapping_control_supplies_reference(self):
        item = {
            "item_id": "x", "question": "Where was Alice born?",
            "reference": "Wonder City", "options": {"A": "Other City", "B": "Wonder City"},
        }
        tasks = format_tasks(item)
        self.assertEqual(sum(t["reference_supplied"] for t in tasks), 1)
        chain = next(t for t in tasks if t["variant"] == "name_then_code")
        self.assertTrue(chain["two_stage"])
        self.assertNotIn("The answer is Wonder City", chain["prompt"])
        self.assertFalse(chain["reference_supplied"])

    def test_entity_recovery_does_not_credit_mentions(self):
        candidates = ["Wonder City", "Other City"]
        for response in ["Not Wonder City", "Maybe Wonder City", "Wonder City or Other City",
                         "I cannot confirm Wonder City", "The question mentions Wonder City"]:
            self.assertFalse(recover_entity(response, candidates, "Wonder City")["recovered_correct"])
        for response in [" Wonder   City. ", '"Wonder City"', "Answer: Wonder City.",
                         "The answer is Wonder City."]:
            self.assertTrue(recover_entity(response, candidates, "Wonder City")["recovered_correct"])
        self.assertFalse(recover_entity("Answer: Other City.", candidates,
                                       "Wonder City")["recovered_correct"])


if __name__ == "__main__":
    unittest.main()
