import copy
import hashlib
import unittest

from exposurelab.io import digest
from natural.claim_audit import validate
from natural.wikidata_claim_packet import (
    article_source, build_items, select_passages, with_entity_descriptions,
    with_historical_context,
)
from tests.test_wikidata_corpus import TIME, record


def example():
    cid = "P50:Q1:Q2"
    candidate = {"candidate_id": cid, "subject_id": "Q1", "object_id": "Q2",
                 "property_id": "P50", "relation": "author"}
    records = {"Q1": record("Q1", "Book"), "Q2": record("Q2", "Ann")}
    for item_id, value in records.items():
        value["content_url"] = "https://www.wikidata.org/wiki/Special:EntityData/" + item_id
    text = "Ann wrote Book."
    reference = {"status": "retrieved_historical_wikitext", "reference_time": TIME,
                 "timestamp": "2024-10-01T00:00:00Z", "content": text, "revid": 999,
                 "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                 "revision_sha1": hashlib.sha1(text.encode()).hexdigest(), "redirect": False}
    context = {"candidate_id": cid, "reference": reference}
    observation = {
        "candidate_id": cid, "relation": "author",
        "subject_iri": "http://www.wikidata.org/entity/Q1",
        "object_iri": "http://www.wikidata.org/entity/Q2",
        "queries": {"pair_passages": {"count": 56789, "documents": [
            {"availability": "retrieved", "text": text, "text_sha256": digest(text),
             "doc_ix": 777, "metadata_raw": "HIDDEN SERVICE METADATA"}]}}}
    historical = {"candidate_id": cid, "statements": [{"rank": "normal", "candidate": "Ann"}]}
    return candidate, historical, records, [context], observation


class WikidataClaimPacketTests(unittest.TestCase):
    def test_packet_has_exact_claim_but_no_counts_or_service_metadata(self):
        import json
        args = example()
        items = build_items(*args, reference_time=TIME)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item["claim"], "Ann wrote Book.")
        self.assertEqual(item["sources"][0]["text"], "Ann wrote Book.")
        self.assertEqual(item["triple"]["object"], "http://www.wikidata.org/entity/Q2")
        self.assertEqual(item["triple"]["predicates"], ["http://www.wikidata.org/prop/direct/P50"])
        encoded = json.dumps(items)
        self.assertNotIn("56789", encoded)
        self.assertNotIn("doc_ix", encoded)
        self.assertNotIn("HIDDEN SERVICE METADATA", encoded)
        self.assertNotIn("count", encoded)
        self.assertTrue(item["development_case"])

    def test_kg_metadata_cannot_be_cited_as_its_own_corroboration(self):
        item = build_items(*example(), reference_time=TIME)[0]
        judgment = {
            "audit_id": item["audit_id"], "subject_identity": "match", "object_identity": "match",
            "passage_evidence": "affirmative", "kg_status": "supported", "issues": [],
            "needs_more_context": False, "passage_rationale": "Direct statement.",
            "kg_rationale": "Candidate statement repeated.",
            "citations": [
                {"source_id": "passage", "quote": "Ann wrote Book.", "supports": "passage"},
                {"source_id": "candidate_statements_to_check_not_corroboration",
                 "quote": "Ann", "supports": "kg"}],
        }
        with self.assertRaises(ValueError):
            validate(judgment, item)

    def test_missing_reference_stays_missing_and_no_passages_stays_empty(self):
        candidate, historical, records, contexts, observation = example()
        item = build_items(candidate, historical, records, [], observation, reference_time=TIME)[0]
        self.assertEqual([s["source_id"] for s in item["sources"]], ["passage"])
        self.assertTrue(any("No historical Wikipedia" in text for text in item["context_limits"]))
        observation["queries"] = {}
        self.assertEqual(build_items(candidate, historical, records, contexts, observation,
                                     reference_time=TIME), [])

    def test_wrong_context_hash_identity_or_date_fails(self):
        *_, contexts, observation = example()
        context = contexts[0]
        for field, value in [("content", "Altered"), ("timestamp", "2025-01-01T00:00:00Z")]:
            changed = copy.deepcopy(context)
            changed["reference"][field] = value
            with self.assertRaises(ValueError):
                article_source(changed, observation["candidate_id"], TIME, 60000)
        with self.assertRaises(ValueError):
            article_source(context, "P50:Q3:Q2", TIME, 60000)

    def test_deduplication_and_selection_ignore_document_order(self):
        *_, observation = example()
        docs = observation["queries"]["pair_passages"]["documents"]
        docs.append(copy.deepcopy(docs[0]))
        self.assertEqual(len(select_passages(observation, 2, "seed")), 1)
        text = "Another passage."
        docs.append({"availability": "retrieved", "text": text, "text_sha256": digest(text)})
        first = select_passages(observation, 1, "seed")
        docs.reverse()
        self.assertEqual(select_passages(observation, 1, "seed"), first)

    def test_supplement_preserves_passage_and_existing_references(self):
        item = build_items(*example(), reference_time=TIME)[0]
        before = copy.deepcopy(item)
        record = {
            "item_id": "Q1", "status": "source_text_available_unvalidated",
            "text": "Book is a novel.", "text_sha256": digest("Book is a novel."),
            "source_line": 10, "source_line_sha256": "rowhash",
            "snapshot_timestamp": None, "historical_revision_verified": False,
        }
        augmented = with_entity_descriptions(
            item, {"Q1": record}, {"url": "https://example.org/source", "sha256": "archivehash"})
        self.assertEqual(item, before)
        self.assertEqual(augmented["sources"][:len(item["sources"])], item["sources"])
        self.assertFalse(augmented["sources"][-1]["individual_article_revision_verified"])
        self.assertTrue(any("changeable claim" in line for line in augmented["context_limits"]))
        self.assertTrue(any("No Wikidata5M" in line for line in augmented["context_limits"]))
        for changed in ({**record, "item_id": "Q3"}, {**record, "text": "Altered"},
                        {**record, "historical_revision_verified": True}):
            with self.assertRaises(ValueError):
                with_entity_descriptions(
                    item, {"Q1": changed}, {"url": "https://example.org/source", "sha256": "archivehash"})

    def test_historical_supplement_preserves_claim_passage_and_input(self):
        candidate, historical, records, contexts, observation = example()
        item = build_items(candidate, historical, records, [], observation, reference_time=TIME)[0]
        before = copy.deepcopy(item)
        augmented = with_historical_context(item, contexts)
        self.assertEqual(item, before)
        for key in ("audit_id", "candidate_id", "claim", "triple", "entity_cards"):
            self.assertEqual(augmented[key], item[key])
        self.assertEqual(augmented["sources"][:len(item["sources"])], item["sources"])
        self.assertEqual(augmented["sources"][-1]["source_id"], "wikipedia_revision_999")
        self.assertFalse(any("No historical Wikipedia" in line for line in augmented["context_limits"]))
        self.assertEqual(with_historical_context(augmented, contexts), augmented)

    def test_historical_supplement_rejects_changed_identity_and_source(self):
        *_, contexts, observation = example()
        item = build_items(*example(), reference_time=TIME)[0]
        for change in ("identity", "same_revision_content"):
            changed = copy.deepcopy(contexts)
            if change == "identity":
                changed[0]["candidate_id"] = "P50:Q99:Q2"
            else:
                text = "Changed reference."
                changed[0]["reference"].update(
                    content=text, content_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    revision_sha1=hashlib.sha1(text.encode()).hexdigest())
            with self.assertRaises(ValueError):
                with_historical_context(item, changed)

    def test_missing_and_truncated_supplements_remain_explicit(self):
        candidate, historical, records, contexts, observation = example()
        item = build_items(candidate, historical, records, [], observation, reference_time=TIME)[0]
        missing = {"candidate_id": candidate["candidate_id"], "reference": {"status": "page_unavailable"}}
        self.assertEqual(with_historical_context(item, [missing]), item)
        augmented = with_historical_context(item, contexts, maximum_article_characters=5)
        self.assertTrue(augmented["sources"][-1]["article_truncated"])
        self.assertEqual(augmented["sources"][-1]["text"], "Ann w")
        self.assertTrue(any("first 5 characters" in line for line in augmented["context_limits"]))


if __name__ == "__main__":
    unittest.main()
