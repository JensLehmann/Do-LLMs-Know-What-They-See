import io
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from natural.wikidata_rest_history import (
    RestHistoryCache, choose_revision, unavailable_entitydata, valid_url, verify_entity,
)


class WikidataRestHistoryTests(unittest.TestCase):
    def test_ordered_boundary_selects_latest_at_or_before_reference(self):
        rows = [{"id": 12, "timestamp": "2025-01-01T00:00:00Z"},
                {"id": 11, "timestamp": "2024-10-01T00:00:00Z"},
                {"id": 10, "timestamp": "2023-01-01T00:00:00Z"}]
        self.assertEqual(choose_revision({"revisions": rows}, "2024-11-01T00:00:00Z")["id"], 11)
        with self.assertRaises(ValueError):
            choose_revision({"revisions": rows[:2]}, "2024-11-01T00:00:00Z",
                            preceding={"id": 12, "timestamp": "2025-01-02T00:00:00Z"})

    def test_history_links_cannot_change_item_or_host(self):
        base = "https://www.wikidata.org/w/rest.php/v1/page/Q1/history"
        self.assertEqual(valid_url(base + "?older_than=12", "Q1"), base + "?older_than=12")
        for url in [base.replace("Q1", "Q2"), base.replace("www.wikidata.org", "example.org"),
                    base + "?older_than=12&filter=minor", base + "?newer_than=12"]:
            with self.assertRaises(ValueError):
                valid_url(url, "Q1")

    def test_exact_revision_content_identity_required(self):
        revision = {"id": 11, "timestamp": "2024-10-01T00:00:00Z"}
        entity = {"id": "Q1", "type": "item", "lastrevid": 11,
                  "modified": revision["timestamp"], "claims": {}}
        result = verify_entity({"entities": {"Q1": entity}}, "Q1", revision, "2024-11-01T00:00:00Z")
        self.assertEqual(result["status"], "retrieved_historical_item")
        entity["lastrevid"] = 12
        with self.assertRaises(ValueError):
            verify_entity({"entities": {"Q1": entity}}, "Q1", revision, "2024-11-01T00:00:00Z")

    def test_pagination_and_response_reuse(self):
        base = "https://www.wikidata.org/w/rest.php/v1/page/Q1/history"
        responses = {
            base: {"revisions": [{"id": 12, "timestamp": "2025-01-01T00:00:00Z"}],
                   "older": base + "?older_than=12"},
            base + "?older_than=12": {
                "revisions": [{"id": 11, "timestamp": "2024-10-01T00:00:00Z"}]},
            "https://www.wikidata.org/wiki/Special:EntityData/Q1.json?revision=11": {
                "entities": {"Q1": {"id": "Q1", "type": "item", "lastrevid": 11,
                                    "modified": "2024-10-01T00:00:00Z", "claims": {}}}},
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
                "natural.wikidata_rest_history.time.sleep"):
            cache = RestHistoryCache(tmp, budget=10, interval=1, maximum_pages=3)
            record = cache.historical("Q1", "2024-11-01T00:00:00Z", transport=responses.__getitem__)
            self.assertEqual(record["revid"], 11)
            self.assertEqual(len(record["history_pages"]), 2)
            same = cache.historical("Q1", "2024-11-01T00:00:00Z",
                                    transport=lambda _: self.fail("Unexpected new request."))
            self.assertEqual(record, same)

    def test_only_matching_unavailable_revision_error_can_be_a_followup_record(self):
        url = "https://www.wikidata.org/wiki/Special:EntityData/Q1.json?revision=11"
        body = "<p>Can&#039;t show revision 11 of entity Q1.</p>"
        failure = unavailable_entitydata(url, 400, body)
        self.assertEqual(failure["retrieval_status"], "entitydata_revision_unavailable")
        for status, text in [(500, body), (400, "Bad request"), (400, body.replace("11", "12"))]:
            self.assertIsNone(unavailable_entitydata(url, status, text))
        self.assertIsNone(unavailable_entitydata(url.replace("Q1", "Q2"), 400, body))
        with tempfile.TemporaryDirectory() as tmp, patch(
                "natural.wikidata_rest_history.urllib.request.urlopen",
                side_effect=urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(body.encode()))):
            cached = RestHistoryCache(tmp, budget=10, interval=1, maximum_pages=3).get(url)
            self.assertEqual(cached["response"], failure)
        base = "https://www.wikidata.org/w/rest.php/v1/page/Q1/history"
        responses = {base: {"revisions": [{"id": 11, "timestamp": "2024-10-01T00:00:00Z"}]},
                     url: failure}
        with tempfile.TemporaryDirectory() as tmp, patch("natural.wikidata_rest_history.time.sleep"):
            result = RestHistoryCache(tmp, budget=10, interval=1, maximum_pages=3).historical(
                "Q1", "2024-11-01T00:00:00Z", transport=responses.__getitem__)
        self.assertEqual(result["status"], "entitydata_revision_unavailable_requires_followup")
        self.assertNotIn("entity", result)


if __name__ == "__main__":
    unittest.main()
