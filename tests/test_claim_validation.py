import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from exposurelab.io import read_json
from natural.claim_audit import human_review_plan
from natural.claim_validation import packet_validation_policy, validate_judgment


def example():
    item = {"audit_id": "A1", "sources": [
        {"source_id": "passage", "text": "Ann\u00a0wrote Book."},
        {"source_id": "reference", "text": "Ann wrote Book."},
    ]}
    judgment = {
        "audit_id": "A1", "subject_identity": "match", "object_identity": "match",
        "passage_evidence": "affirmative", "kg_status": "supported", "issues": [],
        "needs_more_context": False, "passage_rationale": "Direct assertion.",
        "kg_rationale": "Reference supports it.",
        "citations": [{"source_id": "passage", "quote": "Ann wrote Book.", "supports": "passage"},
                      {"source_id": "reference", "quote": "Ann wrote Book.", "supports": "kg"}],
    }
    return item, judgment


class ClaimValidationTests(unittest.TestCase):
    def test_legacy_packets_stay_strict_and_unknown_policy_fails(self):
        self.assertEqual(packet_validation_policy({}), "exact-substring-v2")
        item, judgment = example()
        with self.assertRaises(ValueError):
            validate_judgment(judgment, item)
        with self.assertRaises(ValueError):
            packet_validation_policy({"citation_validation_policy": "fuzzy"})

    def test_prospective_policy_preserves_quotes_labels_and_literal_offsets(self):
        item, judgment = example()
        original = copy.deepcopy(judgment)
        checked = validate_judgment(judgment, item, "unicode-whitespace-only-v1")
        self.assertEqual(checked["judgment"], original)
        self.assertEqual(judgment, original)
        span = checked["citation_spans"][0]
        self.assertEqual(item["sources"][0]["text"][span["start"]:span["end"]],
                         "Ann\u00a0wrote Book.")
        judgment["citations"][0]["quote"] = "Ann did not write Book."
        with self.assertRaises(ValueError):
            validate_judgment(judgment, item, "unicode-whitespace-only-v1")

    def test_review_uses_same_policy_without_dropping_agreed_exclusions(self):
        item, judgment = example()
        judgment.update(kg_status="unresolved", kg_rationale="Missing required context.")
        plan = human_review_plan([item], {"A1": judgment}, {"A1": judgment},
                                 citation_validation_policy="unicode-whitespace-only-v1")
        self.assertEqual(plan["flagged_census"], ["A1"])
        self.assertEqual(plan["citation_validation_policy"], "unicode-whitespace-only-v1")
        with self.assertRaises(ValueError):
            human_review_plan([item], {"A1": judgment}, {"A1": judgment})



if __name__ == "__main__":
    unittest.main()
