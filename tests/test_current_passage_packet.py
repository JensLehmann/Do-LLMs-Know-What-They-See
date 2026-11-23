from copy import deepcopy
import unittest

from exposurelab.io import digest
from natural.current_passage_packet import current_card, judge_item, review_item
from natural.passage_audit import packet_item, prompt
from natural.passage_review_ui import preview_items, render
from natural.wikidata_query import normalize_entities


def fixture():
    candidate = {"candidate_id": "P69:Q1:Q2", "property_id": "P69",
                 "subject_id": "Q1", "object_id": "Q2", "relation": "education",
                 "verdict": "SECRET_JUDGMENT", "count": 999}
    raw = {}
    for item, label in (("Q1", "A person"), ("Q2", "An institute")):
        raw[item] = {
            "id": item, "type": "item", "lastrevid": 123, "modified": "2026-10-27T00:00:00Z",
            "labels": {"mul": {"language": "mul", "value": label}},
            "descriptions": {"en": {"language": "en", "value": "An identity description"}},
            "aliases": {"en": [{"language": "en", "value": "Shared alias"}],
                        "de": [{"language": "de", "value": "Shared alias"}]},
            "claims": {"P1": [{"text": "SECRET_KG_STATEMENT"}]},
        }
    entities = normalize_entities({"entities": raw}, ["Q1", "Q2"])
    text = "A person attended An institute."
    passage = {"availability": "retrieved", "text": text, "text_sha256": digest(text),
               "extractor_label": "SECRET_EXTRACTOR_LABEL", "source_metadata": "SECRET_SOURCE"}
    return candidate, entities, passage


class CurrentPassagePacketTests(unittest.TestCase):
    def test_current_cards_are_identical_for_human_and_models_and_remain_blind(self):
        candidate, entities, passage = fixture()
        original = deepcopy((candidate, entities, passage))
        human = review_item(candidate, entities, passage)
        judge = judge_item(candidate, entities, passage)
        self.assertEqual(judge, packet_item(preview_items([human])[0]))
        self.assertEqual(original, (candidate, entities, passage))
        self.assertEqual(judge["entity_cards"]["subject"]["revision_timestamp"],
                         "2026-10-27T00:00:00Z")
        self.assertEqual(judge["entity_cards"]["subject"]["aliases"],
                         [{"value": "Shared alias", "languages": ["de", "en"]}])
        page, _ = render([human], notice="Fixture", for_review=True)
        for text in ("SECRET_JUDGMENT", "SECRET_KG_STATEMENT", "SECRET_EXTRACTOR_LABEL",
                     "SECRET_SOURCE", "999"):
            self.assertNotIn(text, prompt(judge))
            self.assertNotIn(text, page)

    def test_wrong_entity_or_modified_revision_cannot_enter_card(self):
        _, entities, _ = fixture()
        with self.assertRaises(ValueError):
            current_card("Q2", entities["Q1"])
        altered = deepcopy(entities["Q1"])
        altered["entity"]["lastrevid"] += 1
        altered["entity_json_sha256"] = digest(altered["entity"])
        with self.assertRaisesRegex(ValueError, "revision"):
            current_card("Q1", altered)

    def test_missing_current_identity_is_explicit_without_historical_fallback(self):
        _, entities, _ = fixture()
        missing = normalize_entities({"entities": {"Q1": {"id": "Q1", "missing": True}}}, ["Q1"])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            current_card("Q1", missing["Q1"])
        raw = deepcopy(entities["Q1"]["entity"])
        raw["labels"] = {"de": {"language": "de", "value": "Ein Name"}}
        record = normalize_entities({"entities": {"Q1": raw}}, ["Q1"])["Q1"]
        with self.assertRaisesRegex(ValueError, "English or multilingual"):
            current_card("Q1", record)

    def test_same_claim_and_passage_keep_one_id_for_deduplicated_annotation(self):
        candidate, entities, passage = fixture()
        first = judge_item(candidate, entities, passage)
        other = {**passage, "document_id": "another occurrence"}
        self.assertEqual(first["audit_id"], judge_item(candidate, entities, other)["audit_id"])
        # Occurrence identities and multiplicities belong in the separate sampling key.
        altered = {**passage, "text": passage["text"] + " Added."}
        with self.assertRaisesRegex(ValueError, "original text"):
            judge_item(candidate, entities, altered)
        altered["text_sha256"] = digest(altered["text"])
        self.assertNotEqual(first["audit_id"], judge_item(candidate, entities, altered)["audit_id"])

    def test_wrong_relation_and_unavailable_passage_are_not_silently_rendered(self):
        candidate, entities, passage = fixture()
        for changed_candidate, changed_passage in (
                ({**candidate, "relation": "award"}, passage),
                ({**candidate, "object_id": "Q3"}, passage),
                (candidate, {**passage, "availability": "blocked"})):
            with self.assertRaises(ValueError):
                judge_item(changed_candidate, entities, changed_passage)


if __name__ == "__main__":
    unittest.main()
