import unittest

from natural.answer_equivalence import prepare, prompt, validate


def fixture():
    unit = {"unit_id": "natural:x", "candidate_id": "x", "question": "Name a historical institution.",
            "reference_time": "2026-10-27T05:00:00+00:00", "temporal_scope": "event_by_reference_time",
            "accuracy_eligible": True, "relation": "education"}
    inventory = {
        "accepted_entity_ids": ["Q1"], "accepted_names": {"example university": ["Q1"]},
        "unresolved_names": {},
        "statement_records": [{"item_id": "Q1", "accepted_for_wikidata_reference": True,
                               "names_for_review": ["Example University"]}],
    }
    return unit, inventory


class AnswerEquivalenceTest(unittest.TestCase):
    def test_identical_answers_share_a_case_without_exposing_stage(self):
        unit, inventory = fixture()
        result = prepare([unit], {"x": inventory},
                         {"base": {"natural:x": "E. University"}, "rlvr": {"natural:x": "e. university"}})
        self.assertEqual(len(result["cases"]), 1)
        self.assertEqual(len(result["membership"]), 2)
        text = prompt(result["cases"][0]["input"])
        self.assertNotIn('"stage"', text)
        self.assertNotIn('"confidence"', text)
        self.assertNotIn('"corpus_counts"', text)

    def test_exact_names_precede_nonanswer_rules_and_ineligible_stays_unscored(self):
        unit, inventory = fixture()
        result = prepare([unit], {"x": inventory}, {"base": {"natural:x": "EXAMPLE UNIVERSITY."}})
        self.assertEqual(result["deterministic"][0]["score"], 1)
        self.assertEqual(result["cases"], [])
        unit["accuracy_eligible"] = False
        result = prepare([unit], {"x": inventory}, {"base": {"natural:x": "Example University"}})
        self.assertIsNone(result["deterministic"][0]["score"])

    def test_match_cannot_invent_an_accepted_entity(self):
        unit, inventory = fixture()
        result = prepare([unit], {"x": inventory}, {"base": {"natural:x": "E. University"}})
        case = result["cases"][0]["input"]
        with self.assertRaises(ValueError):
            validate({"decision": "match", "matched_entity_ids": ["Q99"], "reason": "Known elsewhere."}, case)
        with self.assertRaises(ValueError):
            validate({"decision": "no_match", "matched_entity_ids": ["Q1"], "reason": "No."}, case)
        checked = validate({"decision": "match", "matched_entity_ids": ["Q1", "Q1"], "reason": "Same entity."}, case)
        self.assertEqual(checked["matched_entity_ids"], ["Q1"])


if __name__ == "__main__":
    unittest.main()
