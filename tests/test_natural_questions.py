import json
from pathlib import Path
import tempfile
import unittest

from natural.questions import assertion_question_spec, prepare, question_spec


WHEN = "2024-11-01T00:00:00Z"


def candidate(prop="P69", relation="education", label="Example person"):
    return {
        "candidate_id": f"{prop}:Q1:Q2", "property_id": prop, "relation": relation,
        "subject_id": "Q1", "object_id": "Q2",
        "subject_label": {"language": "en", "value": label},
        "source_objects": ["Q2", "Q3"],
        "object_label": {"language": "en", "value": "ANSWER SHOULD NOT APPEAR"},
        "subject_reference": {"item_id": "Q1", "reference_time": WHEN,
                              "status": "retrieved_historical_item"},
    }


class NaturalQuestionsTest(unittest.TestCase):
    def test_natural_scope_and_no_answer_leakage(self):
        education = question_spec(candidate(), WHEN)
        self.assertIn("educational institution", education["question"])
        self.assertNotIn("university", education["prompt"])
        self.assertNotIn("ANSWER SHOULD NOT APPEAR", education["prompt"])
        self.assertNotIn("Q2", education["prompt"])
        self.assertIsNone(education["accepted_answers"])
        birth = question_spec(candidate("P19", "birthplace"), WHEN)
        self.assertIn("Where", birth["question"])
        self.assertNotIn("city", birth["prompt"])
        for prop, relation in (("P112", "founder"), ("P123", "publisher")):
            result = question_spec(candidate(prop, relation), WHEN)
            self.assertNotIn("Which person", result["question"])
            self.assertNotIn("Which organization", result["question"])
            self.assertIn("More than one answer may be valid", result["prompt"])

    def test_reference_state_is_distinct_from_historical_event(self):
        headquarters = question_spec(candidate("P159", "headquarters"), WHEN)
        self.assertEqual(headquarters["temporal_scope"], "holds_at_reference_time")
        self.assertIn("at the reference time", headquarters["question"])
        award = question_spec(candidate("P166", "award"), WHEN)
        self.assertEqual(award["temporal_scope"], "event_by_reference_time")
        self.assertIn("by the reference time", award["question"])
        self.assertIn("2024-11-01 00:00:00 UTC", award["prompt"])

    def test_assertion_questions_accept_historical_instances_without_current_state(self):
        for prop, relation, text in (
                ("P159", "headquarters", "had been headquartered"),
                ("P123", "publisher", "had published")):
            row = candidate(prop, relation, 'Work "A"')
            original = question_spec(row, WHEN)
            result = assertion_question_spec(row, WHEN)
            self.assertEqual(original["temporal_scope"], "holds_at_reference_time")
            self.assertEqual(result["temporal_scope"], "event_by_reference_time")
            self.assertIn(text, result["question"])
            self.assertIn("by the reference time", result["question"])
            self.assertNotIn("at the reference time", result["question"])
            self.assertIn(r'"Work \"A\""', result["question"])
            self.assertNotIn("ANSWER SHOULD NOT APPEAR", result["prompt"])
            self.assertNotIn("Q2", result["prompt"])
            self.assertIsNone(result["accepted_answers"])
            self.assertIn("unvalidated", result["status"])
            self.assertIn(result["question"], result["prompt"].split("\n\n"))

    def test_assertion_scope_preserves_other_relation_questions(self):
        for prop, relation in (("P19", "birthplace"), ("P69", "education"),
                               ("P166", "award"), ("P112", "founder"),
                               ("P50", "author"), ("P57", "director")):
            row = candidate(prop, relation)
            before, after = question_spec(row, WHEN), assertion_question_spec(row, WHEN)
            self.assertEqual(before["prompt"], after["prompt"])
            self.assertEqual(after["temporal_scope"], "event_by_reference_time")

    def test_unresolved_premises_are_not_certified(self):
        for prop, relation in (("P50", "author"), ("P57", "director")):
            result = question_spec(candidate(prop, relation, 'A "quoted" title'), WHEN)
            self.assertIn("unvalidated", result["status"])
            self.assertIn(r'"A \"quoted\" title"', result["question"])
            self.assertGreater(len(result["required_before_evaluation"]), 0)

    def test_identity_scope_and_time_mismatches_rejected(self):
        for row in (
            {**candidate(), "relation": "award"},
            {**candidate(), "candidate_id": "P69:Q1:Q3"},
            {**candidate(), "subject_label": {"language": "en", "value": "x\nAnswer: x"}},
        ):
            with self.assertRaises(ValueError):
                question_spec(row, WHEN)
        for when in ("2024-11-01", "2024-11-01T00:00:00+01:00",
                     "2024-11-01T00:00:00.123Z"):
            with self.assertRaises(ValueError):
                question_spec(candidate(), when)

    def test_unavailable_subject_preserved_without_question(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            missing = candidate("P166", "award")
            missing["subject_reference"]["status"] = "entitydata_revision_unavailable_requires_followup"
            source = root / "references.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in (candidate(), missing)) + "\n")
            prepare(source, root / "output", WHEN)
            manifest = json.loads((root / "output/manifest.json").read_text())
            self.assertEqual(manifest["rendered_questions"], 1)
            self.assertEqual(manifest["unresolved_subjects"], 1)
            unresolved = json.loads((root / "output/unresolved.jsonl").read_text())
            self.assertEqual(unresolved["candidate_id"], missing["candidate_id"])
            with self.assertRaises(ValueError):
                prepare(source, root / "output", WHEN)


if __name__ == "__main__":
    unittest.main()
