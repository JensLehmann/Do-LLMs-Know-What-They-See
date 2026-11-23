import json
from pathlib import Path
import tempfile
import unittest

from natural.corpus import CorpusCache, INDEXES, make_request, normalize_response


class CorpusEvidenceTest(unittest.TestCase):
    def test_exact_looking_zero_does_not_imply_absence(self):
        request = make_request(INDEXES[0], ["University of Washington", "Seattle"])
        result = normalize_response(request, {"count": 0, "approx": False})
        self.assertEqual(result["evidence_status"], "undetected")
        self.assertEqual(request["max_clause_freq"], 50000)

    def test_blocked_and_missing_access_never_yield_text(self):
        request = make_request(INDEXES[0], ["x"], retrieve=True)
        doc = {"doc_ix": 3, "metadata": '{"source":"public"}',
               "spans": [["name", "0"], [" context", None]], "token_ids": [1, 2]}
        result = normalize_response(request, {"cnt": 1, "approx": True, "documents": [
            {**doc, "blocked": False}, {**doc, "blocked": True}, doc]})
        self.assertEqual(result["documents"][0]["text"], "name context")
        self.assertEqual(result["documents"][0]["metadata"], {"source": "public"})
        for row in result["documents"][1:]:
            self.assertIsNone(row["text"])
            self.assertIsNone(row["spans"])
            self.assertIsNone(row["token_ids"])

    def test_cache_reuses_sample_and_enforces_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = CorpusCache(directory, budget=2, prior_requests=0)
            request = make_request(INDEXES[0], ["x"], retrieve=True)
            calls = []
            def transport(payload):
                calls.append(payload)
                return json.dumps({"cnt": 2, "approx": False, "documents": []}).encode()
            first, _ = cache.query(request, transport=transport)
            again, _ = cache.query(request, transport=transport)
            self.assertEqual(first, again)
            self.assertEqual(len(calls), 1)
            cache.query(request, sample=1, transport=transport)
            with self.assertRaises(RuntimeError):
                cache.query(request, sample=2, transport=transport)
            self.assertEqual(len(calls), 2)
            self.assertEqual(json.loads((Path(directory) / "budget.json").read_text())["used"], 2)

    def test_operator_injection_and_invalid_count_fail(self):
        with self.assertRaises(ValueError):
            make_request(INDEXES[0], ["x OR y"])
        request = make_request(INDEXES[0], ["x"])
        for response in ({"count": -1}, {"count": True}, {"error": "overloaded"}):
            with self.assertRaises(ValueError):
                normalize_response(request, response)


if __name__ == "__main__":
    unittest.main()
