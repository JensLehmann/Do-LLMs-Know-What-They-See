import copy
import unittest

from natural.reference_bundles import build_reference_bundles


def item(audit_id="A1"):
    return {
        "audit_id": audit_id, "candidate_id": "P19:Q1:Q2", "relation": "birthplace",
        "schema_version": "claim-audit-v2", "reference_time": "2024-11-01T00:00:00Z",
        "claim": "Person was born in City.",
        "triple": {"subject": "Q1", "predicates": ["P19"], "object": "Q2"},
        "entity_cards": [{"id": "Q1", "label": "Person"}, {"id": "Q2", "label": "City"}],
        "context_limits": ["The reference may be incomplete."],
        "sources": [
            {"source_id": "passage", "text": "Person visited City."},
            {"source_id": "reference", "text": "Person was born in City."},
        ],
    }


class ReferenceBundleTests(unittest.TestCase):
    def test_different_passages_share_context_without_leaking_membership(self):
        first, second = item(), item("A2")
        second["sources"][0]["text"] = "A different corpus passage."
        originals = copy.deepcopy([first, second])
        result = build_reference_bundles([first, second])
        self.assertEqual(len(result["contexts"]), 1)
        self.assertEqual(len(result["memberships"]), 2)
        context = next(iter(result["contexts"].values()))
        self.assertNotIn("audit_id", context)
        self.assertNotIn("memberships", context)
        self.assertEqual(context["sources"], [first["sources"][1]])
        self.assertEqual([first, second], originals)
        context["entity_cards"][0]["label"] = "Modified output"
        self.assertEqual([first, second], originals)

    def test_candidate_id_cannot_merge_changed_evidence_or_scope(self):
        original = item()
        variants = []
        for field, value in (
            ("reference_time", "2019-07-01T00:00:00Z"),
            ("claim", "Person worked in City."),
            ("context_limits", ["This article is a redirect."]),
            ("entity_cards", [{"id": "Q1", "label": "Namesake"}]),
        ):
            other = item(f"A{len(variants) + 2}")
            other[field] = value
            variants.append(other)
        changed_reference = item("A6")
        changed_reference["sources"][1]["text"] = "Person was born elsewhere."
        result = build_reference_bundles([original, *variants, changed_reference])
        self.assertEqual(len(result["contexts"]), 6)

    def test_bad_ids_or_missing_passage_do_not_silently_merge_items(self):
        with self.assertRaisesRegex(ValueError, "unique, nonempty audit"):
            build_reference_bundles([item(), item()])
        missing = item()
        missing["sources"].pop(0)
        with self.assertRaisesRegex(ValueError, "exactly one passage"):
            build_reference_bundles([missing])
        duplicate = item()
        duplicate["sources"].append(copy.deepcopy(duplicate["sources"][0]))
        with self.assertRaisesRegex(ValueError, "Unique source IDs"):
            build_reference_bundles([duplicate])

    def test_reference_changes_keep_both_versions_without_relabeling(self):
        first, second = item(), item("A2")
        second["sources"][1]["revision"] = "later-revision"
        result = build_reference_bundles([first, second])
        self.assertEqual(len(result["contexts"]), 2)
        for context in result["contexts"].values():
            self.assertNotIn("kg_status", context)
            self.assertNotIn("passage_evidence", context)


if __name__ == "__main__":
    unittest.main()
