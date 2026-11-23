import unittest

from exposurelab.io import digest
from natural import passage_output
from tests.test_structured_passage_v4 import answer, item


class PassageOutputTests(unittest.TestCase):
    def test_backend_identity_binding_preserves_the_complete_judgment(self):
        packet, expected = item(), answer()
        output = {k: v for k, v in expected.items() if k != "audit_id"}
        bound = passage_output.bind_output(output, packet, expected_item_sha256=digest(packet))
        self.assertEqual(bound["judgment"], expected)
        self.assertNotIn('"audit_id"', passage_output.prompt(packet))
        self.assertNotIn("audit_id", passage_output.schema()["properties"])

    def test_foreign_request_and_model_supplied_identity_are_rejected(self):
        packet = item()
        output = {k: v for k, v in answer().items() if k != "audit_id"}
        with self.assertRaises(ValueError):
            passage_output.bind_output(output, packet, expected_item_sha256="0"*64)
        output["audit_id"] = packet["audit_id"]
        with self.assertRaises(ValueError):
            passage_output.bind_output(output, packet, expected_item_sha256=digest(packet))

    def test_nonexistent_citation_is_still_invalid(self):
        packet = item()
        output = {k: v for k, v in answer().items() if k != "audit_id"}
        output["passage_evidence"]["evidence_ids"] = ["P9999"]
        with self.assertRaises(ValueError):
            passage_output.bind_output(output, packet, expected_item_sha256=digest(packet))

    def test_repeated_valid_citation_preserves_meaning_and_raw_output(self):
        packet = item()
        output = {k: v for k, v in answer().items() if k != "audit_id"}
        output["subject_identity"]["evidence_ids"] = ["P0001", "P0001"]
        bound = passage_output.bind_output(output, packet, expected_item_sha256=digest(packet))
        self.assertEqual(bound["judgment"], answer())
        self.assertEqual(output["subject_identity"]["evidence_ids"], ["P0001", "P0001"])
        self.assertEqual(bound["duplicate_evidence_references_removed"], {"subject_identity": 1})

    def test_incomplete_panel_is_explicit_and_model_names_are_not_exposed(self):
        packet = item()
        records = {"A": {"status": "valid_judgment", "judgment": answer()},
                   "B": {"status": "error_preserved_no_retry"}}
        text, order = passage_output.adjudication_prompt(packet, records, members=["A", "B"], seed=7)
        self.assertEqual(set(order), {"A", "B"})
        self.assertIn("missing_or_invalid_assessment", text)
        self.assertIn("valid_assessment", text)
        self.assertNotIn('"audit_id"', text)


if __name__ == "__main__":
    unittest.main()
