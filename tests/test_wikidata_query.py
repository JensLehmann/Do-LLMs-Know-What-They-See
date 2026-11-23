import unittest

from natural.wikidata_query import (
    attach_statements, entity_request, normalize_entities, parse_sample, sample_query,
)


def statement(obj, rank="normal", **extra):
    snak = {"snaktype": "value", "property": "P19", "datatype": "wikibase-item",
            "datavalue": {"type": "wikibase-entityid",
                          "value": {"entity-type": "item", "numeric-id": int(obj[1:]), "id": obj}}}
    return {"rank": rank, "mainsnak": snak, **extra}


def records(statements):
    return normalize_entities({"entities": {
        "Q1": {"id": "Q1", "type": "item", "lastrevid": 10, "modified": "2026-10-26T12:00:00Z",
               "claims": {"P19": statements}},
        "Q2": {"id": "Q2", "type": "item", "lastrevid": 20, "modified": "2026-10-26T12:00:01Z",
               "claims": {}},
    }}, ["Q1", "Q2"])


class WikidataQueryTests(unittest.TestCase):
    def test_query_uses_each_literal_property_with_fixed_seed(self):
        query = sample_query(["P19", "P69"], limit=600, seed=123)
        self.assertIn("?subject wdt:P19 ?object", query)
        self.assertIn("?subject wdt:P69 ?object", query)
        self.assertEqual(query.count('bd:sample.sampleType "RANDOM"'), 2)
        self.assertEqual(query.count("bd:sample.seed 123"), 2)
        self.assertNotIn("FILTER", query)
        with self.assertRaises(ValueError):
            sample_query(["P19 . ?a ?b ?c"], limit=600, seed=123)

    def test_invalid_object_and_duplicate_are_retained_as_exclusions(self):
        row = {k: {"type": "uri", "value": value} for k, value in {
            "subject": "http://www.wikidata.org/entity/Q1",
            "predicate": "http://www.wikidata.org/prop/direct/P19",
            "object": "http://www.wikidata.org/entity/Q2"}.items()}
        non_item = {**row, "object": {"type": "uri", "value": "http://www.wikidata.org/.well-known/genid/unknown"}}
        response = {"head": {"vars": list(row)}, "results": {"bindings": [row, row, non_item]}}
        result = parse_sample(response, ["P19"])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["raw_bindings"], 3)
        self.assertEqual(len(result["excluded_bindings"]), 2)
        self.assertEqual(result["excluded_bindings"][0]["reason"], "duplicate_triple")
        self.assertEqual(result["excluded_bindings"][1]["binding"], non_item)

    def test_http_success_does_not_hide_maxlag_or_missing_items(self):
        with self.assertRaisesRegex(ValueError, "API error"):
            normalize_entities({"error": {"code": "maxlag"}}, ["Q1"])
        missing = normalize_entities({"entities": {"Q1": {"id": "Q1", "missing": ""}}}, ["Q1"])
        self.assertEqual(missing["Q1"]["status"], "missing_from_entity_api")
        self.assertNotIn("languages", entity_request(["Q2", "Q1"]))

    def test_qualifiers_are_preserved_and_rank_discrepancy_is_flagged(self):
        rows = [statement("Q2", qualifiers={"P580": [{"snaktype": "somevalue", "property": "P580"}]}),
                statement("Q3", rank="preferred")]
        candidate = {"candidate_id": "P19:Q1:Q2", "subject_id": "Q1", "property_id": "P19", "object_id": "Q2"}
        result = attach_statements(candidate, records(rows))
        self.assertEqual(result["statements"], rows)
        self.assertEqual(result["best_rank_item_objects"], ["Q3"])
        self.assertEqual(result["nondeprecated_item_objects"], ["Q2", "Q3"])
        self.assertEqual(result["statement_status"], "query_entity_revision_discrepancy")

    def test_preferred_unknown_value_prevents_fallback_to_normal_rank(self):
        rows = [statement("Q2"), {"rank": "preferred", "mainsnak": {
            "snaktype": "somevalue", "property": "P19"}}]
        candidate = {"candidate_id": "P19:Q1:Q2", "subject_id": "Q1", "property_id": "P19", "object_id": "Q2"}
        result = attach_statements(candidate, records(rows))
        self.assertEqual(result["best_rank_item_objects"], [])
        self.assertEqual(result["statement_status"], "query_entity_revision_discrepancy")


if __name__ == "__main__":
    unittest.main()
