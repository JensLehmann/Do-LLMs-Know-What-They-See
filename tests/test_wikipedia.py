import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from exposurelab.io import read_json
from natural.reference_sample import select_candidates
from natural.wikipedia import (WikipediaCache, historical_request, normalize_historical,
                               normalize_revisions, revisions_request)


class WikipediaTest(unittest.TestCase):
    def response(self, text="Some [[reference]] evidence."):
        return {"query": {"pages": [{
            "pageid": 12, "ns": 0, "title": "Current name",
            "revisions": [{"revid": 345, "parentid": 344, "timestamp": "2024-10-01T00:00:00Z",
                           "sha1": hashlib.sha1(text.encode()).hexdigest(),
                           "slots": {"main": {"contentmodel": "wikitext", "content": text}}}],
        }]}}

    def test_history_identity_time_and_checksum_are_required(self):
        request = historical_request(12, "2024-11-01T00:00:00Z")
        self.assertEqual(normalize_historical(request, self.response())["status"],
                         "retrieved_historical_wikitext")
        for field, value in (("timestamp", "2025-01-01T00:00:00Z"), ("sha1", "wrong")):
            response = self.response()
            response["query"]["pages"][0]["revisions"][0][field] = value
            with self.assertRaises(ValueError):
                normalize_historical(request, response)
        with self.assertRaises(ValueError):
            normalize_historical(historical_request(13, request["rvstart"]), self.response())

    def test_missing_and_suppressed_content_are_explicit(self):
        request = historical_request(12, "2024-11-01T00:00:00Z")
        response = self.response()
        response["query"]["pages"][0]["revisions"][0]["texthidden"] = True
        self.assertEqual(normalize_historical(request, response)["status"], "content_unavailable")
        response["query"]["pages"][0]["revisions"] = []
        self.assertEqual(normalize_historical(request, response)["status"], "no_revision_at_reference_time")
        with self.assertRaises(ValueError):
            normalize_historical(request, {"error": {"code": "maxlag"}})

    def test_source_revision_missingness_and_wrong_identity(self):
        request = revisions_request([345, 456, 567])
        response = self.response()
        response["query"]["badrevids"] = {"456": {"revid": 456}}
        result = normalize_revisions(request, response)
        self.assertEqual(result[345]["page_id"], 12)
        self.assertEqual(result[456]["status"], "unavailable_source_revision")
        self.assertEqual(result[567]["status"], "source_revision_not_returned")
        with self.assertRaises(ValueError):
            normalize_revisions(revisions_request([456]), self.response())

    def test_cache_reuse_budget_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            client = WikipediaCache(temp, budget=2, interval=0, prior_requests=1)
            request = revisions_request([345])
            first = client.query(request, transport=lambda _: json.dumps(self.response()).encode())
            second = client.query(request, transport=lambda _: self.fail("Should use cache"))
            self.assertEqual(first, second)
            self.assertEqual(read_json(Path(temp) / "budget.json")["used"], 2)
            with self.assertRaises(RuntimeError):
                client.query(revisions_request([999]), transport=lambda _: b"{}")
            cachefile = next(p for p in Path(temp).glob("*.json") if p.name != "budget.json")
            corrupted = read_json(cachefile)
            corrupted["response"]["query"]["pages"][0]["title"] = "Changed"
            cachefile.write_text(json.dumps(corrupted))
            with self.assertRaises(ValueError):
                client.query(request)

    def test_selection_ignores_metadata_and_source_order(self):
        rows = [{"candidate_id": f"{rel}:{i}", "relation": rel, "metadata": i % 2}
                for rel in ("a", "b") for i in range(10)]
        a = select_candidates(rows, 3, "fixed")
        b = select_candidates([{**r, "metadata": 100} for r in reversed(rows)], 3, "fixed")
        self.assertEqual([r["candidate_id"] for r in a], [r["candidate_id"] for r in b])
        self.assertEqual(len(a), 6)


if __name__ == "__main__":
    unittest.main()
