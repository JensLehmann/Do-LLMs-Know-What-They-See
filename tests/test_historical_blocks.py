from copy import deepcopy
import unittest

from exposurelab.io import digest
from natural.historical_blocks import historical_additions
from natural.leakage_blocks import build_blocks


class HistoricalBlockTests(unittest.TestCase):
    def fixture(self):
        statement = {"id": "s1", "rank": "deprecated", "mainsnak": {
            "property": "P50", "snaktype": "value",
            "datavalue": {"type": "wikibase-entityid", "value": {"id": "Q3"}}}}
        entity = {"id": "Q1", "lastrevid": 42, "labels": {"en": {"value": "Book"}},
                  "claims": {"P50": [statement]}}
        record = {"item_id": "Q1", "revid": 42, "entity": entity,
                  "entity_json_sha256": digest(entity),
                  "status": "retrieved_historical_item",
                  "reference_time": "2024-11-01T00:00:00Z", "timestamp": "2024-10-01T00:00:00Z"}
        reference = {
            "candidate_id": "P50:Q1:Q2", "subject_id": "Q1", "object_id": "Q2",
            "property_id": "P50", "source_objects": ["Q2"],
            "status": "historical_evidence_only_validation_pending",
            "subject_reference": {"revid": 42, "entity_json_sha256": digest(entity)},
            "statements": [statement],
            "object_values_all_ranks": [{"object_id": "Q3", "rank": "deprecated", "statement_id": "s1"}],
        }
        return reference, record

    def test_deprecated_alternative_connects_blocks_without_asserting_truth(self):
        reference, record = self.fixture()
        result = historical_additions([reference], [record], record["reference_time"])
        self.assertEqual(result["candidate_item_additions"]["P50:Q1:Q2"], ["Q3"])
        rows = [{"candidate_id": "dev", "entity_ids": ["Q1", "Q2", "Q3"]},
                {"candidate_id": "new", "entity_ids": ["Q4", "Q3"]}]
        blocks = build_blocks(rows, {q: [q] for q in ["Q1", "Q2", "Q3", "Q4"]}, {"dev"})
        self.assertEqual(blocks["excluded_connected_candidate_ids"], ["dev", "new"])
        self.assertEqual(result["coverage"][0]["historical_objects_without_names"], ["Q3"])

    def test_unavailable_is_unresolved_not_empty_answer_evidence(self):
        reference, record = self.fixture()
        record = {k: record[k] for k in ("item_id", "reference_time")}
        record["status"] = "entitydata_revision_unavailable_requires_followup"
        result = historical_additions([reference], [record], record["reference_time"])
        self.assertIn(reference["candidate_id"], result["unresolved_candidates"])
        self.assertEqual(result["coverage"], [])

    def test_checksum_future_date_and_statement_subset_are_rejected(self):
        reference, record = self.fixture()
        for change in ("checksum", "future", "subset"):
            ref, rec = deepcopy(reference), deepcopy(record)
            if change == "checksum":
                rec["entity"]["labels"]["en"]["value"] = "Edited"
            elif change == "future":
                rec["timestamp"] = "2025-01-01T00:00:00Z"
            else:
                ref["statements"] = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                historical_additions([ref], [rec], record["reference_time"])

    def test_language_filter_preserves_default_and_english_variants(self):
        reference, record = self.fixture()
        record["entity"]["labels"].update({"mul": {"value": "Default"}, "fr": {"value": "Livre"}})
        record["entity"]["aliases"] = {"en-gb": [{"value": "Alternative"}], "fr": [{"value": "Autre"}]}
        record["entity_json_sha256"] = digest(record["entity"])
        reference["subject_reference"]["entity_json_sha256"] = record["entity_json_sha256"]
        before = deepcopy((reference, record))
        result = historical_additions([reference], [record], record["reference_time"])
        self.assertEqual(result["historical_names"]["Q1"], ["Alternative", "Book", "Default"])
        self.assertEqual((reference, record), before)


if __name__ == "__main__":
    unittest.main()
