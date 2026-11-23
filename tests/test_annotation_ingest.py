import unittest

from natural.annotation_ingest import join_annotations, outcome
from natural.evidence_audit import public_row


class AnnotationIngestTest(unittest.TestCase):
    def key(self, aid="A0001"):
        return {
            "audit_id": aid, "frame": "pair_retrieval", "rule_status": "unflagged_rule_match",
            "relation": "author", "subject": "A Work", "object": "A Writer",
            "subject_iri": "http://example.test/work", "object_iri": "http://example.test/writer",
            "text": "A Writer wrote A Work.", "multiplicity": 3,
            "audit_inclusion_probability": .25, "stratum_selected": 2, "stratum_population": 8,
        }

    def row(self, key=None):
        key = key or self.key()
        return {**public_row(key, 0), "audit_id": key["audit_id"],
                "identity_match": "yes", "evidence": "affirmative", "reviewer": "test-reviewer"}

    def test_weights_missing_rows_and_uncertainty_are_preserved(self):
        keys = [self.key("A0001"), self.key("A0002"), self.key("A0003")]
        rows = [self.row(keys[0]), {**self.row(keys[1]), "identity_match": "uncertain"}]
        joined = join_annotations(keys, rows)
        self.assertEqual([r["annotation"]["outcome"] for r in joined],
                         ["affirmative", "unresolved", "incomplete"])
        self.assertEqual(joined[0]["audit_weight_unique_records"], 4)
        self.assertEqual(joined[0]["audit_weight_original_records"], 12)
        self.assertFalse(joined[-1]["annotation_row_present"])

    def test_modified_metadata_duplicate_ids_and_invalid_weights_are_rejected(self):
        for rows in [[{**self.row(), "passage": "Edited evidence"}],
                     [self.row(), self.row()],
                     [{**self.row(), "audit_id": "unknown"}],
                     [{**self.row(), "extra": "column"}]]:
            with self.assertRaises(ValueError):
                join_annotations([self.key()], rows)
        for update in [{"audit_inclusion_probability": 0},
                       {"audit_inclusion_probability": .5}, {"multiplicity": 0}]:
            with self.assertRaises(ValueError):
                join_annotations([{**self.key(), **update}], [self.row()])

    def test_identity_evidence_and_completion_are_distinct(self):
        self.assertEqual(outcome("no", "affirmative", "r"), "negative")
        self.assertEqual(outcome("yes", "quoted", "r"), "negative")
        self.assertEqual(outcome("yes", "uncertain", "r"), "unresolved")
        self.assertEqual(outcome("yes", "affirmative", ""), "incomplete")
        with self.assertRaises(ValueError):
            outcome("yes", "probably", "r")


if __name__ == "__main__":
    unittest.main()
