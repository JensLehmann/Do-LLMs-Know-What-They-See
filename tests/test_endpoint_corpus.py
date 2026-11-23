from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from exposurelab.io import atomic_json, file_digest, write_jsonl
from natural.endpoint_corpus import load_frame, query_plan
from natural.wikidata_query import attach_statements
from tests.test_wikidata_query import records, statement


class EndpointCorpusTests(unittest.TestCase):
    def setUp(self):
        self.entities = records([statement("Q2")])
        for key, label in [("Q1", "A Person"), ("Q2", "A City")]:
            record = self.entities[key]
            record["entity"]["labels"] = {"en": {"language": "en", "value": label}}
            from exposurelab.io import digest
            record["entity_json_sha256"] = digest(record["entity"])
        self.original = {"candidate_id": "P19:Q1:Q2", "subject_id": "Q1",
                         "property_id": "P19", "object_id": "Q2", "relation": "birthplace"}
        self.policy = {"index": "v4_olmo-mix-1124_llama", "max_clause_freq": 500000,
                       "max_diff_tokens": 100, "maxnum": 10, "max_disp_len": 1000}

    def test_queries_keep_literal_labels_and_revision_provenance(self):
        candidate = attach_statements(self.original, self.entities)
        plan = query_plan(candidate, self.entities, self.policy)
        self.assertEqual(len(plan["requests"]), 4)
        self.assertEqual(plan["requests"]["pair_proximity_count"]["query"], "A Person AND A City")
        self.assertEqual(plan["surfaces"]["subject"]["source_revid"], 10)
        self.assertEqual(plan["statement_status"], "sampled_value_present_at_best_rank")

    def test_unavailable_name_remains_missing_and_never_becomes_zero(self):
        from exposurelab.io import digest
        self.entities["Q2"]["entity"]["labels"] = {}
        self.entities["Q2"]["entity_json_sha256"] = digest(self.entities["Q2"]["entity"])
        plan = query_plan(attach_statements(self.original, self.entities), self.entities, self.policy)
        self.assertEqual(set(plan["requests"]), {"subject_phrase"})
        self.assertNotIn("count", plan)
        self.assertEqual(plan["surfaces"]["object"]["status"],
                         "missing_english_or_multilingual_default_label")

    def test_complete_frame_recomputes_rank_and_entity_joins(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            original = folder / "source.jsonl"
            write_jsonl(original, [self.original])
            write_jsonl(folder / "entities.jsonl", self.entities.values())
            candidate = attach_statements(self.original, self.entities)
            write_jsonl(folder / "candidates.jsonl", [candidate])
            atomic_json(folder / "policy.json", {"purpose": "fixture"})
            complete = {
                "status": "current_entity_frame_complete_validation_pending",
                "policy_sha256": file_digest(folder / "policy.json"),
                "source_candidates_sha256": file_digest(original),
                "candidates_sha256": file_digest(folder / "candidates.jsonl"),
                "entities_sha256": file_digest(folder / "entities.jsonl"),
                "candidates": 1, "entities": 2,
            }
            atomic_json(folder / "complete.json", complete)
            result = load_frame(folder, original, file_digest(folder / "complete.json"))
            self.assertEqual(result[0], [candidate])
            altered = deepcopy(candidate)
            altered["best_rank_item_objects"] = ["Q3"]
            write_jsonl(folder / "candidates.jsonl", [altered])
            complete["candidates_sha256"] = file_digest(folder / "candidates.jsonl")
            atomic_json(folder / "complete.json", complete)
            with self.assertRaisesRegex(ValueError, "reconciliation"):
                load_frame(folder, original, file_digest(folder / "complete.json"))


if __name__ == "__main__":
    unittest.main()
