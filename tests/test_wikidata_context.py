import copy
import hashlib
import unittest

from exposurelab.io import digest
from natural.wikidata_context import plan_reference, retrieve_context, retrieve_redirect_followup
from natural.wikipedia import (
    normalize_redirect_title, normalize_title, redirect_title_request, title_request,
)


class WikidataContextTests(unittest.TestCase):
    def subject(self):
        entity = {
            "id": "Q1", "type": "item", "lastrevid": 7, "modified": "2024-01-01T00:00:00Z",
            "sitelinks": {"enwiki": {"site": "enwiki", "title": "Work"}}}
        return {
            "item_id": "Q1", "revid": 7, "timestamp": entity["modified"],
            "reference_time": "2024-11-01T00:00:00Z",
            "status": "retrieved_historical_item", "entity": entity,
            "entity_json_sha256": digest(entity),
            "route": "rest_history_then_exact_entitydata_revision"}

    def test_title_discovery_preserves_normalization_but_refuses_redirect_resolution(self):
        request = title_request("work")
        response = {"query": {
            "normalized": [{"from": "work", "to": "Work"}],
            "pages": [{"title": "Work", "ns": 0, "pageid": 8, "revisions": [{"revid": 9}]}]}}
        self.assertEqual(normalize_title(request, response)["page_id"], 8)
        response["query"]["redirects"] = [{"from": "work", "to": "Work"}]
        with self.assertRaises(ValueError):
            normalize_title(request, response)
        with self.assertRaises(ValueError):
            title_request("Work|Another")

    def test_historical_subject_and_content_checksum_required(self):
        candidate = {"candidate_id": "P50:Q1:Q2", "subject_id": "Q1"}
        subject = self.subject()
        self.assertEqual(plan_reference(candidate, subject)["historical_sitelink"]["title"], "Work")
        subject["entity"]["sitelinks"]["enwiki"]["title"] = "Other"
        with self.assertRaises(ValueError):
            plan_reference(candidate, subject)
        with self.assertRaises(ValueError):
            plan_reference({**candidate, "subject_id": "Q2"}, self.subject())

    def test_missing_sitelink_is_unresolved_without_network_or_fact_exclusion(self):
        subject = self.subject()
        subject["entity"]["sitelinks"] = {}
        subject["entity_json_sha256"] = digest(subject["entity"])
        class NeverQuery:
            def query(self, request):
                raise AssertionError("No network needed without a sitelink.")
        result = retrieve_context({"candidate_id": "P50:Q1:Q2", "subject_id": "Q1"},
                                  subject, NeverQuery())
        self.assertEqual(result["status"], "no_historical_english_sitelink")
        self.assertNotIn("valid", result)

    def test_current_title_mapping_does_not_become_historical_proof(self):
        class MissingClient:
            def query(self, request):
                response = {"query": {"pages": [{"title": "Work", "ns": 0, "missing": True}]}}
                return {"response": response, "response_sha256": digest(response)}
        result = retrieve_context({"candidate_id": "P50:Q1:Q2", "subject_id": "Q1"},
                                  self.subject(), MissingClient())
        self.assertEqual(result["status"], "current_title_mapping_unresolved")

    def test_context_navigation_keeps_fragment_without_asserting_entity_equivalence(self):
        request = redirect_title_request("Award")
        response = {"query": {
            "redirects": [{"from": "Award", "to": "Broad concept", "tofragment": "Specific award"}],
            "pages": [{"title": "Broad concept", "ns": 0, "pageid": 8,
                       "revisions": [{"revid": 9}]}]}}
        result = normalize_redirect_title(request, response)
        self.assertEqual(result["redirect_chain"][0]["tofragment"], "Specific award")
        self.assertEqual(result["requested_title"], "Award")
        self.assertEqual(result["current_title"], "Broad concept")
        response["query"]["redirects"][0]["from"] = "Some other award"
        with self.assertRaises(ValueError):
            normalize_redirect_title(request, response)

    def test_followup_preserves_original_lookup_and_checks_historical_content(self):
        prior = {
            "candidate_id": "P50:Q1:Q2", "subject_id": "Q1",
            "reference_time": "2024-11-01T00:00:00Z",
            "historical_sitelink": {"site": "enwiki", "title": "Work"},
            "status": "historical_article_context_requires_followup",
            "reference": {"status": "no_revision_at_reference_time", "page_id": 99}}
        saved = copy.deepcopy(prior)
        content = "'''Work''' is a novel."
        class Client:
            def query(self, request):
                if "titles" in request:
                    response = {"query": {
                        "redirects": [{"from": "Work", "to": "Work (novel)"}],
                        "pages": [{"title": "Work (novel)", "ns": 0, "pageid": 8,
                                   "revisions": [{"revid": 9}]}]}}
                else:
                    assert request["pageids"] == "8" and request["rvstart"] == prior["reference_time"]
                    response = {"query": {"pages": [{
                        "title": "Work (novel)", "ns": 0, "pageid": 8,
                        "revisions": [{"revid": 7, "timestamp": "2024-01-01T00:00:00Z",
                                       "sha1": hashlib.sha1(content.encode()).hexdigest(),
                                       "slots": {"main": {"contentmodel": "wikitext",
                                                          "content": content}}}]}]}}
                return {"response": response, "response_sha256": digest(response)}
        result = retrieve_redirect_followup(prior, Client())
        self.assertEqual(prior, saved)
        self.assertEqual(result["original_context_sha256"], digest(prior))
        self.assertEqual(result["reference"]["revid"], 7)
        self.assertEqual(result["status"], "additional_historical_context_requires_semantic_review")


if __name__ == "__main__":
    unittest.main()
