import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from natural.wikidata_history import (
    HistoricalCache, ServiceBusy, candidate_reference, english_context_label,
    historical_request, normalize, sha1_hex,
)


def fixture():
    entity = {"id": "Q123", "type": "item", "labels": {"en": {"language": "en", "value": "A"}},
              "claims": {"P166": [
                  {"id": "Q123$one", "rank": "preferred",
                   "mainsnak": {"property": "P166", "snaktype": "value", "datatype": "wikibase-item",
                                "datavalue": {"value": {"entity-type": "item", "id": "Q456"}}},
                   "qualifiers": {"P585": [{"time": "+2020-00-00T00:00:00Z"}]},
                   "references": [{"hash": "source"}]},
                  {"id": "Q123$two", "rank": "normal",
                   "mainsnak": {"property": "P166", "snaktype": "novalue"}},
              ]}}
    content = json.dumps(entity)
    revision = {"revid": 11, "timestamp": "2024-01-01T00:00:00Z",
                "sha1": hashlib.sha1(content.encode()).hexdigest(),
                "slots": {"main": {"contentmodel": "wikibase-item", "content": content}}}
    response = {"query": {"pages": [{"pageid": 100, "ns": 0, "title": "Q123", "revisions": [revision]}]}}
    return historical_request("Q123", "2024-11-01T00:00:00Z"), response


class WikidataHistoryTests(unittest.TestCase):
    def test_multilingual_default_name_preserves_its_actual_language(self):
        entity = {"labels": {"mul": {"language": "mul", "value": "Douglas Adams"},
                             "de": {"language": "de", "value": "Douglas Adams"}}}
        self.assertEqual(english_context_label(entity), entity["labels"]["mul"])
        entity["labels"]["en"] = {"language": "en", "value": "English name"}
        self.assertEqual(english_context_label(entity)["value"], "English name")
        self.assertIsNone(english_context_label({"labels": {"de": entity["labels"]["de"]}}))

    def test_full_statement_context_is_retained_without_accepting_truth(self):
        request, response = fixture()
        record = normalize(request, response)
        candidate = {"candidate_id": "P166:Q123:Q456", "subject_id": "Q123",
                     "property_id": "P166", "object_id": "Q456"}
        row = candidate_reference(candidate, record, {})
        self.assertEqual(row["status"], "historical_evidence_only_validation_pending")
        self.assertEqual(row["statements"], record["entity"]["claims"]["P166"])
        self.assertTrue(row["candidate_present_in_any_rank"])
        candidate["object_id"] = "Q999"
        self.assertFalse(candidate_reference(candidate, record, {})["candidate_present_in_any_rank"])

    def test_wrong_time_identity_and_content_are_rejected(self):
        request, original = fixture()
        for field, value in [("timestamp", "2025-01-01T00:00:00Z"), ("sha1", "0" * 40)]:
            response = copy.deepcopy(original)
            response["query"]["pages"][0]["revisions"][0][field] = value
            with self.assertRaises(ValueError):
                normalize(request, response)
        response = copy.deepcopy(original)
        response["query"]["pages"][0]["title"] = "Q999"
        with self.assertRaises(ValueError):
            normalize(request, response)

    def test_backpressure_is_not_missing_data(self):
        request, _ = fixture()
        with self.assertRaises(ServiceBusy):
            normalize(request, {"error": {"code": "maxlag", "info": "lagged"}})

    def test_cache_checks_source_and_records_retry_delay(self):
        request, response = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            cache = HistoricalCache(tmp, budget=10, interval=1)
            saved = cache.query(request, transport=lambda _: response)
            again = cache.query(request, transport=lambda _: self.fail("Cache should be reused."))
            self.assertEqual(saved, again)
            state = json.loads((Path(tmp) / "budget.json").read_text())
            self.assertEqual(state["used"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            cache = HistoricalCache(tmp, budget=10, interval=1)
            with self.assertRaises(ServiceBusy):
                cache.query(request, transport=lambda _: {"error": {"code": "maxlag"}})
            state = json.loads((Path(tmp) / "budget.json").read_text())
            self.assertGreater(state["not_before"], state["last_request"])
            self.assertEqual(len(list(Path(tmp).glob("*.attempt-*.json"))), 1)

    def test_sha1_accepts_hex_and_base36_without_guessing_content(self):
        self.assertEqual(sha1_hex("z"), f"{35:040x}")
        self.assertEqual(sha1_hex("a" * 40), "a" * 40)
        with self.assertRaises(ValueError):
            sha1_hex("x" * 40)

    def test_missing_at_reference_time_is_explicit(self):
        request, response = fixture()
        response["query"]["pages"][0]["revisions"] = []
        self.assertEqual(normalize(request, response)["status"], "no_revision_at_reference_time")


if __name__ == "__main__":
    unittest.main()
