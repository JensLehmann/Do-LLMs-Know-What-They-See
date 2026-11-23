import copy
import json
import re
import unittest

from natural.claim_audit import human_review_plan, validate
from natural.claim_review_ui import render


def example(key="A0001"):
    item = {"audit_id": key, "sources": [
        {"source_id": "passage", "text": "Zoia Horn defended intellectual freedom."},
        {"source_id": "reference", "text": "awards = [[Intellectual freedom#Award|Freedom Award]]"},
    ]}
    judgment = {
        "audit_id": key, "subject_identity": "match", "object_identity": "match",
        "passage_evidence": "different_relation", "kg_status": "malformed",
        "issues": ["section_anchor_conflation"], "needs_more_context": False,
        "passage_rationale": "Defending a principle does not assert receipt of an award.",
        "kg_rationale": "The link identifies an award in a section, not the whole concept.",
        "citations": [
            {"source_id": "passage", "quote": "defended intellectual freedom", "supports": "passage"},
            {"source_id": "reference", "quote": "[[Intellectual freedom#Award|Freedom Award]]",
             "supports": "kg"},
        ],
    }
    return item, judgment


class ClaimAuditTests(unittest.TestCase):
    def test_identity_and_malformed_claim_are_independent(self):
        item, judgment = example()
        self.assertEqual(validate(judgment, item)["object_identity"], "match")

    def test_hallucinated_or_wrong_source_citation_rejected(self):
        item, judgment = example()
        judgment["citations"][1]["quote"] = "Unknown Award"
        with self.assertRaisesRegex(ValueError, "quote a supplied"):
            validate(judgment, item)
        item, judgment = example()
        judgment["citations"][1]["supports"] = "passage"
        with self.assertRaisesRegex(ValueError, "cannot substitute"):
            validate(judgment, item)

    def test_other_and_uncertain_are_real_options(self):
        item, judgment = example()
        judgment.update(kg_status="other", issues=["other"], needs_more_context=True)
        validate(judgment, item)
        judgment["issues"] = []
        with self.assertRaisesRegex(ValueError, "Other labels"):
            validate(judgment, item)


    def test_review_preserves_untrusted_text_and_uses_new_storage_key(self):
        item, _ = example()
        item["sources"][0]["text"] = '</script><script>alert("corpus")</script>'
        html = render([item], "frozen-packet")
        self.assertNotIn(item["sources"][0]["text"], html)
        data = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
        self.assertEqual(json.loads(data.group(1))["items"], [item])
        self.assertIn("exposurelab-claim-review-v2:", html)
        self.assertIn("connect-src 'none'", html)

    def test_model_responses_are_absent_even_when_supplied(self):
        item, judgment = example()
        judgment["kg_rationale"] = "PRIVATE_JUDGMENT_SENTINEL"
        judges = {"PRIVATE_MODEL_SENTINEL": {item["audit_id"]: judgment}}
        html = render([item], "unchanged-packet", judges)
        self.assertNotIn("PRIVATE_JUDGMENT_SENTINEL", html)
        self.assertNotIn("PRIVATE_MODEL_SENTINEL", html)
        self.assertNotIn("judgeDetails", html)
        self.assertNotIn("ontoggle", html)
        data = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
        packet = json.loads(data.group(1))
        self.assertNotIn("judges", packet)
        self.assertEqual(packet["model_response_visibility"], "absent")
        self.assertEqual(packet["packet_sha256"], "unchanged-packet")
        self.assertEqual(packet["items"], [item])
        self.assertIn("models_revealed:false", html)  # Legacy answer schema remains loadable.
        inspection = render([item], "unchanged-packet", judges, include_judgments=True)
        self.assertIn("PRIVATE_JUDGMENT_SENTINEL", inspection)
        self.assertIn("judgeDetails", inspection)

    def test_random_agreement_review_has_probability_and_excludes_development(self):
        items, left = [], {}
        for n in range(8):
            item, judgment = example(f"A{n}")
            judgment.update(kg_status="supported", issues=[])
            items.append(item)
            left[item["audit_id"]] = judgment
        items[0]["development_case"] = True
        right = copy.deepcopy(left)
        right["A1"]["kg_status"] = "unresolved"
        plan = human_review_plan(items, left, right, random_count=2)
        self.assertEqual(plan["flagged_census"], ["A1"])
        self.assertEqual(plan["development_cases"], ["A0"])
        self.assertEqual(plan["agreement_inclusion_probability"], 2 / 6)
        self.assertEqual(len(plan["random_agreement_sample"]), 2)


if __name__ == "__main__":
    unittest.main()
