import unittest

from natural.current_frame import current_inventory, development_overlap, english_names
from natural.wikidata_query import ENTITY, normalize_entities


def statement(item, rank="normal"):
    return {"id": "Q1$" + item, "rank": rank, "mainsnak": {
        "snaktype": "value", "property": "P19", "datatype": "wikibase-item",
        "datavalue": {"type": "wikibase-entityid", "value": {
            "entity-type": "item", "id": item, "numeric-id": int(item[1:])}}}}


def record(item, name, statements=()):
    entity = {"id": item, "type": "item", "lastrevid": 1,
              "modified": "2026-10-27T00:00:00Z",
              "labels": {"en": {"language": "en", "value": name}},
              "claims": {"P19": list(statements)}}
    return normalize_entities({"entities": {item: entity}}, [item])[item]


class CurrentFrameTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {"candidate_id": "P19:Q1:Q2", "subject_id": "Q1",
                          "property_id": "P19", "object_id": "Q2"}

    def test_all_rank_alternatives_produce_explicit_metadata_worklist(self):
        current = current_inventory([self.candidate], [
            record("Q1", "Person", [statement("Q2"), statement("Q3", "deprecated")]),
            record("Q2", "City")])
        self.assertEqual(current["additional_entity_requests"],
                         [{"item_id": "Q3", "needed_by": ["P19:Q1:Q2"]}])
        self.assertEqual(current["rows"][0]["entity_ids"], [ENTITY + q for q in ["Q1", "Q2", "Q3"]])
        self.assertEqual(current["candidate_metadata"][0]["current_metadata_unavailable"], ["Q3"])

    def test_historical_aliases_cannot_resolve_missing_current_metadata(self):
        current = current_inventory([self.candidate], [
            record("Q1", "Person", [statement("Q2"), statement("Q3")]), record("Q2", "City")])
        development = {"status": "development_inventory_for_blocking_only", "rows": [],
                       "aliases": {ENTITY + "Q3": ["Historical label"]}}
        result = development_overlap(current, development)
        self.assertEqual(result["primary_candidates_with_unresolved_current_metadata"], ["P19:Q1:Q2"])
        self.assertEqual(result["remaining_before_semantic_and_temporal_eligibility"], [])

    def test_cross_source_name_collision_blocks_without_asserting_equivalence(self):
        current = current_inventory([self.candidate], [
            record("Q1", "Person", [statement("Q2")]), record("Q2", "City")])
        iri = "http://dbpedia.org/resource/Example"
        development = {"status": "development_inventory_for_blocking_only",
                       "rows": [{"candidate_id": "old", "entity_ids": [iri]}],
                       "aliases": {iri: ["  CITY "]}}
        result = development_overlap(current, development)
        self.assertEqual(result["excluded_primary_candidates"], ["P19:Q1:Q2"])

    def test_same_candidate_across_versions_unions_alternative_ids(self):
        second = {"candidate_id": "P19:Q4:Q5", "subject_id": "Q4",
                  "property_id": "P19", "object_id": "Q5"}
        current = current_inventory([self.candidate, second], [
            record("Q1", "Person", [statement("Q2")]), record("Q2", "City"),
            record("Q4", "Another person", [statement("Q5")]), record("Q5", "Another city")])
        development = {"status": "development_inventory_for_blocking_only",
                       "rows": [{"candidate_id": "P19:Q1:Q2", "entity_ids": [ENTITY + "Q1", ENTITY + "Q5"]}],
                       "aliases": {ENTITY + "Q5": ["Old city"]}}
        result = development_overlap(current, development)
        self.assertEqual(result["excluded_primary_candidates"], ["P19:Q1:Q2", "P19:Q4:Q5"])

    def test_changed_payload_or_duplicate_records_fail(self):
        subject, obj = record("Q1", "Person", [statement("Q2")]), record("Q2", "City")
        subject["entity"]["labels"]["en"]["value"] = "Changed"
        with self.assertRaises(ValueError):
            current_inventory([self.candidate], [subject, obj])
        with self.assertRaises(ValueError):
            current_inventory([self.candidate], [obj, obj])

    def test_english_default_and_regional_names_only(self):
        entity = {"labels": {lang: {"value": value} for lang, value in [
            ("en", "One"), ("mul", "Default"), ("en-gb", "British"), ("de", "German")]},
                  "aliases": {"en": [{"value": "Alias"}], "fr": [{"value": "French"}]}}
        self.assertEqual(english_names(entity), ["Alias", "British", "Default", "One"])


if __name__ == "__main__":
    unittest.main()
