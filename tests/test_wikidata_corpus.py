import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from exposurelab.io import atomic_json, digest, file_digest, read_json, write_jsonl
from natural.wikidata_corpus import entity_surface, main, query_plan

INDEX = "v4_olmo-mix-1124_llama"
TIME = "2024-11-01T00:00:00Z"


def record(item_id, label, language="en"):
    entity = {"id": item_id, "type": "item", "lastrevid": 123,
              "modified": "2024-10-01T00:00:00Z",
              "labels": {language: {"language": language, "value": label}}}
    return {"item_id": item_id, "status": "retrieved_historical_item",
            "route": "rest_history_then_exact_entitydata_revision",
            "reference_time": TIME, "revid": 123, "timestamp": entity["modified"],
            "entity": entity, "entity_json_sha256": digest(entity)}


class WikidataCorpusTests(unittest.TestCase):
    def test_names_are_literal_with_language_and_source_identity(self):
        row = record("Q1", "Ann (writer)", "mul")
        result = entity_surface("Q1", row, TIME, INDEX)
        self.assertEqual(result["surface"], "Ann (writer)")
        self.assertEqual(result["language"], "mul")
        self.assertEqual(result["record_sha256"], digest(row))

    def test_unavailable_is_not_undetected_and_no_alias_fallback(self):
        result = entity_surface("Q1", None, TIME, INDEX)
        self.assertEqual(result["status"], "unavailable_historical_record")
        self.assertNotIn("surface", result)
        row = record("Q1", "Ann")
        row["entity"]["labels"] = {}
        row["entity"]["aliases"] = {"en": [{"value": "Ann"}]}
        row["entity_json_sha256"] = digest(row["entity"])
        self.assertEqual(entity_surface("Q1", row, TIME, INDEX)["status"],
                         "missing_english_or_multilingual_default_label")

    def test_tampered_or_wrong_date_or_wrong_entity_rejected(self):
        for change in ("entity", "date", "id"):
            row = record("Q1", "Ann")
            if change == "entity":
                row["entity"]["labels"]["en"]["value"] = "Someone else"
            elif change == "date":
                row["reference_time"] = "2025-11-01T00:00:00Z"
            else:
                row["item_id"] = "Q2"
            with self.assertRaises(ValueError):
                entity_surface("Q1", row, TIME, INDEX)

    def test_plan_keeps_missing_endpoints_and_uses_fixed_options(self):
        candidate = {"subject_id": "Q1", "object_id": "Q2"}
        policy = {"reference_time": TIME, "index": INDEX, "max_clause_freq": 50000,
                  "max_diff_tokens": 100, "maxnum": 10, "max_disp_len": 1024}
        records = {"Q1": record("Q1", "Book"), "Q2": record("Q2", "Ann")}
        original = copy.deepcopy(records)
        surfaces, requests = query_plan(candidate, records, policy)
        self.assertEqual(requests["pair_passages"]["query"], "Book AND Ann")
        self.assertEqual(requests["pair_passages"]["max_diff_tokens"], 100)
        self.assertEqual(records, original)
        del records["Q2"]
        surfaces, requests = query_plan(candidate, records, policy)
        self.assertEqual(set(requests), {"subject_phrase"})
        self.assertEqual(surfaces["object"]["status"], "unavailable_historical_record")
        self.assertNotIn("pair_proximity_count", requests)

    def test_full_worker_records_all_queries_and_does_not_resend_completed_run(self):
        import natural.wikidata_corpus as module
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs, output = root / "references", root / "output"
            candidate = {"candidate_id": "P50:Q1:Q2", "subject_id": "Q1",
                         "object_id": "Q2", "relation": "author"}
            write_jsonl(refs / "selected-candidates.jsonl", [candidate])
            atomic_json(refs / "identity.json", {"reference": "fixed"})
            atomic_json(refs / "candidates/P50_Q1_Q2.json", candidate)
            for item_id, label in [("Q1", "Book"), ("Q2", "Ann")]:
                atomic_json(refs / f"entities/{item_id}.json", record(item_id, label))
            policy = {
                "reference_time": TIME, "index": INDEX, "max_clause_freq": 50000,
                "max_diff_tokens": 100, "maxnum": 10, "max_disp_len": 1024,
                "selected_candidates_sha256": file_digest(refs / "selected-candidates.jsonl"),
                "reference_identity_sha256": file_digest(refs / "identity.json"),
                "processor_sha256": file_digest(Path(module.__file__)),
                "dependencies_sha256": {}, "maximum_uncached_queries": 4,
                "minimum_request_interval_seconds": 5, "maximum_wall_seconds": 300,
                "request_budget": 50000, "interpretation": ["No semantic labels."],
            }
            atomic_json(root / "policy.json", policy)
            response = ({"request_number": 1, "observed_at": TIME, "response_sha256": "fixed"},
                        {"count": 0, "evidence_status": "undetected", "documents": [],
                         "approx": False})
            args = ["wikidata_corpus", "--references", str(refs), "--output", str(output),
                    "--policy", str(root / "policy.json"), "--cache", str(root / "cache")]
            with patch("sys.argv", args), patch.object(module.time, "sleep"), \
                    patch.object(module.CorpusCache, "query", return_value=response) as query:
                main()
                self.assertEqual(query.call_count, 4)
                self.assertEqual(read_json(output / "state.json")["status"], "complete")
                main()
                self.assertEqual(query.call_count, 4)
                (output / "observations.jsonl").write_text("tampered\n")
                with self.assertRaisesRegex(ValueError, "observations changed"):
                    main()


if __name__ == "__main__":
    unittest.main()
