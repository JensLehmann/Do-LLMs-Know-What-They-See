import json
from pathlib import Path
import tempfile
import unittest

from natural.annotation_exchange import export_requests, import_responses
from natural.passage_protocol_v4 import prepare_item


class AnnotationExchangeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.item = prepare_item({
            "audit_id": "example", "claim_sentence": "Mara Lin wrote Glass Atlas.",
            "triple": {"subject": "urn:book", "object": "urn:person",
                       "predicates": ["http://www.wikidata.org/prop/direct/P50"]},
            "entity_cards": {"subject": {"iri": "urn:book", "label": "Glass Atlas"},
                             "object": {"iri": "urn:person", "label": "Mara Lin"}},
            "passage": "Glass Atlas was written by Mara Lin.",
        })
        (self.root / "items.jsonl").write_text(json.dumps(self.item) + "\n")
        export_requests(self.root / "items.jsonl", self.root / "requests")

    def answer(self):
        def field(label):
            return {"label": label, "rationale": "The passage states this.", "evidence_ids": ["P0001"]}
        return {"subject_identity": field("mentioned"), "object_identity": field("mentioned"),
                "passage_evidence": field("asserted"), "candidate_problem": ""}

    def ingest(self, records):
        source = self.root / "responses.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in records))
        return import_responses(self.root / "requests", source, "judge-a", self.root / "result")

    def test_provider_independent_round_trip(self):
        result = self.ingest([{"request_id": "r000000", "status": "completed", "judgment": self.answer()}])
        self.assertEqual(result["status"], "complete")
        record = json.loads((self.root / "result/judgments.jsonl").read_text())
        self.assertEqual(record["judgment"]["audit_id"], "example")

    def test_missing_and_truncated_are_not_negative_evidence(self):
        result = self.ingest([{"request_id": "r000000", "status": "truncated"}])
        self.assertEqual(result["valid"], 0)
        record = json.loads((self.root / "result/judgments.jsonl").read_text())
        self.assertNotIn("judgment", record)
        self.assertEqual(record["status"], "truncated")

    def test_unknown_and_duplicate_ids_fail(self):
        with self.assertRaises(ValueError):
            self.ingest([{"request_id": "unknown", "status": "refused"}])

    def test_invalid_quote_ids_remain_invalid(self):
        answer = self.answer()
        answer["passage_evidence"]["evidence_ids"] = ["P9999"]
        result = self.ingest([{"request_id": "r000000", "status": "completed", "judgment": answer}])
        self.assertEqual(result["valid"], 0)
        self.assertEqual(json.loads((self.root / "result/judgments.jsonl").read_text())["status"],
                         "invalid_judgment")


if __name__ == "__main__":
    unittest.main()
