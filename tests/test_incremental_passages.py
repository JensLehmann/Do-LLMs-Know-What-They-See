from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from exposurelab.io import atomic_json, digest
from natural.incremental_passages import snapshot_passages


class IncrementalPassagesTest(unittest.TestCase):
    def test_pending_query_does_not_become_a_completed_empty_query(self):
        candidate = {"candidate_id": "x", "relation": "author"}
        request = {"index": "example", "query_type": "search_docs", "query": "x"}
        plan = {"candidate_id": "x", "candidate_sha256": digest(candidate),
                "requests": {"pair_passages": request}}
        with tempfile.TemporaryDirectory() as tmp:
            result = snapshot_passages({"a": [plan]}, {"a": tmp}, [candidate], {})
            self.assertEqual(result["coverage"]["a"]["pending_passage_queries"], 1)
            self.assertEqual(result["queries"], {})
            path = Path(tmp) / (digest(request) + ".json")
            atomic_json(path, {"request": request, "request_sha256": digest(request),
                               "documents": [], "approx": True, "response_sha256": "r"})
            result = snapshot_passages({"a": [plan]}, {"a": tmp}, [candidate], {})
            self.assertEqual(result["coverage"]["a"]["pending_passage_queries"], 0)
            self.assertEqual(result["coverage"]["a"]["completed_passage_queries"], 1)
            self.assertTrue(next(iter(result["queries"].values()))["approx"])

    def test_shared_text_is_annotated_once_but_keeps_both_memberships(self):
        candidate = {"candidate_id": "x", "relation": "author"}
        with tempfile.TemporaryDirectory() as tmp:
            plans, folders = {}, {}
            for model in ("a", "b"):
                folder = Path(tmp) / model
                folder.mkdir()
                request = {"index": model, "query_type": "search_docs", "query": "x"}
                plan = {"candidate_id": "x", "candidate_sha256": digest(candidate),
                        "requests": {"pair_passages": request}}
                plans[model], folders[model] = [plan], folder
                atomic_json(folder / (digest(request) + ".json"), {
                    "request": request, "request_sha256": digest(request),
                    "documents": [{"availability": "retrieved", "text": "Same passage"}],
                    "approx": False, "response_sha256": "r"})
            with patch("natural.incremental_passages.judge_item", return_value={"audit_id": "A1"}), \
                    patch("natural.incremental_passages.prepare_item", side_effect=lambda x: x):
                result = snapshot_passages(plans, folders, [candidate], {})
            self.assertEqual(len(result["items"]), 1)
            self.assertEqual(len(result["frame"][0]["occurrences"]), 2)
            plans["a"][0]["candidate_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                snapshot_passages(plans, folders, [candidate], {})


if __name__ == "__main__":
    unittest.main()
