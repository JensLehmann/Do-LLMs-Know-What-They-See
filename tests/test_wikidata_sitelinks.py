from copy import deepcopy
import unittest

from natural.wikidata_sitelinks import normalize, request


class SitelinkTests(unittest.TestCase):
    def test_missing_link_is_distinct_from_unavailable_item(self):
        query = request(["Q2", "Q1", "Q3"])
        response = {"entities": {
            "Q1": {"id": "Q1", "type": "item", "lastrevid": 10, "modified": "2026-10-27T00:00:00Z",
                   "sitelinks": {"enwiki": {"site": "enwiki", "title": "Example"}}},
            "Q2": {"id": "Q2", "type": "item", "lastrevid": 11, "modified": "2026-10-27T01:00:00Z",
                   "sitelinks": {}},
            "Q3": {"id": "Q3", "missing": ""},
        }}
        result = normalize(query, response)
        self.assertEqual(result["Q1"]["status"], "english_sitelink_recorded")
        self.assertEqual(result["Q1"]["revision"], 10)
        self.assertEqual(result["Q2"]["status"], "english_sitelink_not_recorded")
        self.assertEqual(result["Q3"]["status"], "wikidata_item_unavailable")

    def test_service_errors_missing_items_and_changed_id_are_not_missing_link_labels(self):
        query = request(["Q1"])
        response = {"entities": {"Q1": {
            "id": "Q1", "type": "item", "lastrevid": 10, "modified": "2026-10-27T00:00:00Z",
            "sitelinks": {},
        }}}
        for variant in ({"error": {"code": "maxlag"}}, {"entities": {}},
                        {"entities": {"Q1": {**response["entities"]["Q1"], "id": "Q2"}}}):
            with self.assertRaises(ValueError):
                normalize(query, variant)
        altered = deepcopy(response)
        altered["entities"]["Q1"].pop("sitelinks")
        with self.assertRaises(ValueError):
            normalize(query, altered)

    def test_request_scope_is_bounded(self):
        with self.assertRaises(ValueError):
            request(["Q0"])
        with self.assertRaises(ValueError):
            request([f"Q{i}" for i in range(1, 52)])
        self.assertEqual(request(["Q2", "Q1", "Q1"])["ids"], "Q1|Q2")


if __name__ == "__main__":
    unittest.main()
