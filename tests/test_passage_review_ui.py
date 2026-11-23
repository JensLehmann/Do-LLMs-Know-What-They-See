from copy import deepcopy
import json
import re
import unittest

from natural.passage_review_ui import preview_items, render


def item():
    cards = {role: {"iri": f"http://www.wikidata.org/entity/{entity}",
                   "name": {"surface": name, "language": "en"},
                   "descriptions": {"value": description},
                   "english_aliases_unverified": [{"value": name + " alias"}],
                   "revid": 123, "timestamp": "2024-01-01T00:00:00Z",
                   "unregistered": "SECRET_CARD_FIELD"}
             for role, entity, name, description in (
                 ("subject", "Q1", "A person", "researcher"),
                 ("object", "Q2", "An institute", "university"))}
    return {"audit_id": "example", "candidate_id": "P69:Q1:Q2", "relation": "education",
            "claim": "A person studied at an institute.", "entity_cards": cards,
            "triple": {"subject": cards["subject"]["iri"], "object": cards["object"]["iri"],
                       "predicates": ["http://www.wikidata.org/prop/direct/P69"]},
            "sources": [{"source_id": "passage", "text": "She studied at the institute."},
                        {"source_id": "old-reference", "text": "SECRET_REFERENCE_TEXT"}],
            "judges": {"model": "SECRET_MODEL_VERDICT"}}


class PassageReviewTests(unittest.TestCase):
    def test_review_uses_separate_storage_without_hidden_model_outputs(self):
        page, payload = render([item()], notice="Development review", for_review=True)
        _, preview = render([item()], notice="Preview")
        self.assertEqual(payload["version"], "passage-human-review-v1")
        self.assertNotEqual(payload["packet_sha256"], preview["packet_sha256"])
        self.assertNotIn("No reannotation is requested", page)
        self.assertNotIn("SECRET_MODEL_VERDICT", page)
        self.assertIn("Export reviews", page)

    def test_aliases_keep_language_tags_without_repeating_the_same_name(self):
        original = item()
        original["entity_cards"]["subject"]["wikidata_aliases"] = {
            "ru": [{"language": "ru", "value": "Captain Saver"}],
            "mul": [{"language": "mul", "value": "Captain Saver"}],
        }
        aliases = preview_items([original])[0]["entity_cards"]["subject"]["aliases"]
        self.assertEqual(aliases, [{"value": "Captain Saver", "languages": ["mul", "ru"]}])

    def test_only_declared_identity_metadata_and_passage_enter_preview(self):
        original = item()
        before = deepcopy(original)
        page, payload = render([original], notice="Development preview")
        self.assertEqual(before, original)
        for secret in ("SECRET_REFERENCE_TEXT", "SECRET_MODEL_VERDICT", "SECRET_CARD_FIELD"):
            self.assertNotIn(secret, page)
        self.assertNotIn("kg_status", page)
        self.assertNotIn("reference excerpts", page.lower())
        row = payload["items"][0]
        self.assertEqual(row["passage"], "She studied at the institute.")
        self.assertEqual(row["entity_cards"]["subject"]["description"], "researcher")
        self.assertIn("mentioned", payload["labels"]["subject_identity"])
        self.assertNotIn("match", payload["labels"]["subject_identity"])
        self.assertNotIn("different_referent", payload["labels"]["subject_identity"])

    def test_untrusted_content_cannot_become_markup(self):
        original = item()
        text = '</script><script>alert("source")</script>'
        original["sources"][0]["text"] = text
        page, payload = render([original], notice="<script>bad()</script>")
        self.assertNotIn(text, page)
        self.assertNotIn("<script>bad()", page)
        encoded = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)[1]
        self.assertEqual(json.loads(encoded)["items"][0]["passage"], text)
        self.assertIn("connect-src 'none'", page)
        self.assertIn("localStorage.setItem(key", page)
        self.assertNotIn("exposurelab-claim-review-v2:", page)

    def test_ambiguous_or_mismatched_input_rejected(self):
        with self.assertRaises(ValueError):
            preview_items([item(), item()])
        original = item()
        original["entity_cards"]["object"]["iri"] = "http://www.wikidata.org/entity/Q3"
        with self.assertRaisesRegex(ValueError, "disagree"):
            preview_items([original])
        original = item()
        original["sources"].append(original["sources"][0])
        with self.assertRaisesRegex(ValueError, "Exactly one"):
            preview_items([original])


if __name__ == "__main__":
    unittest.main()
