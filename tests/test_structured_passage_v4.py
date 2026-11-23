from copy import deepcopy
import json
import unittest

from natural.passage_protocol_v4 import (
    categorical_signature, prepare_item, prompt, schema, validate,
)


def item():
    return prepare_item({
        "audit_id": "probe", "claim_sentence": "Mara Lin wrote Glass Atlas.",
        "triple": {"subject": "urn:book:hardcover", "object": "urn:person:mara",
                   "predicates": ["http://www.wikidata.org/prop/direct/P50"]},
        "entity_cards": {
            "subject": {"iri": "urn:book:hardcover", "label": "Glass Atlas",
                        "description": "hardcover edition"},
            "object": {"iri": "urn:person:mara", "label": "Mara Lin"},
        },
        "passage": "Glass Atlas by Mara\u00a0Lin.\n\nA book in twelve chapters.",
    })


def answer():
    def field(label):
        return {"label": label, "rationale": "Supported by the passage.", "evidence_ids": ["P0001"]}
    return {"audit_id": "probe", "subject_identity": field("mentioned"),
            "object_identity": field("mentioned"), "passage_evidence": field("asserted"),
            "candidate_problem": ""}


class StructuredPassageV4Test(unittest.TestCase):
    def test_preserves_rdf_and_passage_without_forwarding_old_scope_rule(self):
        packet = item()
        self.assertEqual(packet["triple"]["subject"], "urn:book:hardcover")
        self.assertNotIn("relation_rule", packet)
        self.assertNotIn("entity_scope", packet)
        text = prompt(packet)
        self.assertNotIn('"utf8_start"', text)
        self.assertIn("Mara\u00a0Lin", text)
        self.assertEqual(text, prompt(json.loads(json.dumps(packet, sort_keys=True))))
        validate(answer(), packet)

    def test_quote_choice_and_rationale_are_not_category_disagreement(self):
        a, b = answer(), answer()
        b["subject_identity"]["rationale"] = "A different explanation."
        b["subject_identity"]["evidence_ids"] = ["P0001", "P0002"]
        self.assertEqual(categorical_signature(a), categorical_signature(b))
        b["passage_evidence"]["label"] = "uncertain"
        self.assertNotEqual(categorical_signature(a), categorical_signature(b))

    def test_schema_is_in_common_supported_subset(self):
        allowed = {"type", "properties", "required", "additionalProperties", "enum", "items", "pattern"}
        def walk(node):
            self.assertFalse(set(node) - allowed)
            if node.get("type") == "object":
                self.assertIs(node["additionalProperties"], False)
                self.assertEqual(set(node["required"]), set(node["properties"]))
                for child in node["properties"].values():
                    walk(child)
            if "items" in node:
                walk(node["items"])
        walk(schema())


    def test_semantic_reference_checks_remain_after_structured_generation(self):
        a = answer()
        a["subject_identity"]["evidence_ids"] = ["P9999"]
        with self.assertRaises(ValueError):
            validate(a, item())
        a = answer()
        a["subject_identity"]["label"] = "uncertain"
        with self.assertRaises(ValueError):
            validate(a, item())
        a["passage_evidence"]["label"] = "not_assessable"
        validate(a, item())



if __name__ == "__main__":
    unittest.main()
