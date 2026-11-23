import json
from pathlib import Path
import tempfile
import unittest
import urllib.error

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural import corpus_execution
from natural.corpus import INDEXES, make_request


class CorpusExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plan = self.root / "plan"
        self.cache = self.root / "cache"
        self.clock = 0
        self.calls = []
        self.requests = [
            make_request(INDEXES[0], ["Alpha"]),
            make_request(INDEXES[0], ["Alpha", "Beta"]),
        ]
        base = {
            "relation": "birthplace", "subject_id": "Q1", "object_id": "Q2",
            "surfaces": {"subject": {"status": "available"}, "object": {"status": "available"}},
            "statement_status": "sampled_value_present_at_best_rank",
        }
        self.plans = [
            {**base, "candidate_id": "P19:Q1:Q2", "requests": {
                "subject_phrase": self.requests[0], "pair_proximity_count": self.requests[1]}},
            {**base, "candidate_id": "P19:Q1:Q3", "object_id": "Q3",
             "surfaces": {"subject": {"status": "available"},
                          "object": {"status": "missing_english_or_multilingual_default_label"}},
             "requests": {"subject_phrase": self.requests[0]}},
        ]
        write_jsonl(self.plan / "plans.jsonl", self.plans)
        write_jsonl(self.plan / "requests.jsonl",
                    [{"request_sha256": digest(r), "request": r} for r in self.requests])
        atomic_json(self.plan / "complete.json", {
            "status": "queries_prepared_not_executed", "candidates": 2, "distinct_requests": 2,
            "plans_sha256": file_digest(self.plan / "plans.jsonl"),
            "requests_sha256": file_digest(self.plan / "requests.jsonl"),
        })

    def policy(self, name, maximum=2):
        path = self.root / (name + ".json")
        atomic_json(path, {
            "processor_sha256": file_digest(Path(corpus_execution.__file__)),
            "dependency_sha256": {
                name: file_digest(Path(corpus_execution.__file__).with_name(name))
                for name in ("corpus.py", "corpus_sample.py")},
            "plan_manifest_sha256": file_digest(self.plan / "complete.json"),
            "minimum_request_interval_seconds": 5, "maximum_wall_seconds": 120,
            "maximum_new_requests": maximum, "shared_cache_request_budget": 20,
            "prior_diagnostic_requests": 0,
        })
        return path

    def sleep(self, amount):
        self.clock += amount

    def transport(self, request):
        self.calls.append((self.clock, request))
        return json.dumps({"count": 0, "approx": True}).encode()

    def execute(self, name, maximum=2, transport=None):
        return corpus_execution.execute(
            self.plan, self.policy(name, maximum), self.cache, self.root / name,
            transport=transport or self.transport, monotonic=lambda: self.clock, sleep=self.sleep)

    def test_shared_query_is_requested_once_and_missing_queries_stay_absent(self):
        self.execute("first")
        self.assertEqual([time for time, _ in self.calls], [0, 5])
        rows = list(read_jsonl(self.root / "first/observations.jsonl"))
        self.assertEqual(rows[0]["queries"]["subject_phrase"], rows[1]["queries"]["subject_phrase"])
        self.assertNotIn("object_phrase", rows[1]["queries"])
        pair = rows[0]["queries"]["pair_proximity_count"]
        self.assertEqual(pair["evidence_status"], "undetected")
        self.assertIs(pair["approx"], True)
        self.assertEqual(read_json(self.cache / "budget.json")["used"], 2)

    def test_cached_replay_needs_no_requests_and_preserves_acquisition_records(self):
        self.execute("first")
        self.execute("cached", maximum=0,
                     transport=lambda _: self.fail("A cached response must not be requested again."))
        self.assertEqual(read_json(self.root / "cached/complete.json")["new_requests"], 0)
        self.assertEqual(list(read_jsonl(self.root / "first/observations.jsonl")),
                         list(read_jsonl(self.root / "cached/observations.jsonl")))
        with self.assertRaises(FileExistsError):
            self.execute("cached", maximum=0)

    def test_request_budget_stops_without_inventing_a_zero_and_reuses_success(self):
        with self.assertRaisesRegex(RuntimeError, "request limit"):
            self.execute("limited", maximum=1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(read_json(self.cache / "budget.json")["used"], 1)
        self.assertFalse((self.root / "limited/complete.json").exists())
        self.assertEqual(read_json(self.root / "limited/state.json")["status"], "stopped_requires_review")
        self.execute("continued", maximum=1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(read_json(self.root / "continued/complete.json")["new_requests"], 1)

    def test_service_error_is_not_a_missing_entity_or_zero_count(self):
        with self.assertRaises(ValueError):
            self.execute("failed", transport=lambda _: b'{"error":"unavailable"}')
        self.assertFalse((self.root / "failed/complete.json").exists())
        self.assertFalse((self.root / "failed/observations.jsonl").exists())
        self.assertEqual(read_json(self.root / "failed/state.json")["completed_queries"], 0)

    def test_no_request_starts_without_enough_time_for_its_timeout(self):
        def slow_response(request):
            result = self.transport(request)
            self.clock += 26
            return result
        with self.assertRaisesRegex(TimeoutError, "remaining wall budget"):
            self.execute("timed", transport=slow_response)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(read_json(self.cache / "budget.json")["used"], 1)
        self.assertFalse((self.root / "timed/complete.json").exists())

    def test_request_inventory_cannot_include_an_unplanned_query(self):
        rows = list(read_jsonl(self.plan / "requests.jsonl"))
        rows[1] = {"request_sha256": digest(self.requests[0]), "request": self.requests[0]}
        write_jsonl(self.plan / "requests.jsonl", rows)
        manifest = read_json(self.plan / "complete.json")
        manifest["requests_sha256"] = file_digest(self.plan / "requests.jsonl")
        atomic_json(self.plan / "complete.json", manifest)
        with self.assertRaisesRegex(ValueError, "Duplicate or mismatched"):
            self.execute("bad")
        self.assertFalse((self.root / "bad").exists())

    def test_bounded_throttle_recovery_honors_backoff_and_counts_each_attempt(self):
        policy = read_json(self.policy("retry", maximum=2))
        policy.update(throttle_retries=2, maximum_wall_seconds=2000)
        cache = corpus_execution.PacedCache(
            self.cache, policy, lambda *_: None, monotonic=lambda: self.clock, sleep=self.sleep)
        def response(request):
            self.calls.append((self.clock, request))
            if len(self.calls) == 1:
                raise urllib.error.HTTPError("https://example.invalid", 429, "throttle",
                                             {"Retry-After": "600"}, None)
            return b'{"count": 2, "approx": false}'
        _, result = cache.query(self.requests[0], retries=0, transport=response)
        self.assertEqual(result["count"], 2)
        self.assertEqual([t for t, _ in self.calls], [0, 600])
        self.assertEqual(read_json(self.cache / "budget.json")["used"], 2)

    def test_throttle_recovery_is_opt_in_and_never_exceeds_two_retries(self):
        policy = read_json(self.policy("no_retry", maximum=3))
        policy.update(maximum_wall_seconds=2000)
        def unavailable(request):
            self.calls.append((self.clock, request))
            raise urllib.error.HTTPError("https://example.invalid", 429, "throttle", {}, None)
        cache = corpus_execution.PacedCache(
            self.cache, policy, lambda *_: None, monotonic=lambda: self.clock, sleep=self.sleep)
        with self.assertRaises(urllib.error.HTTPError):
            cache.query(self.requests[0], retries=0, transport=unavailable)
        self.assertEqual(len(self.calls), 1)
        policy.update(throttle_retries=2)
        cache = corpus_execution.PacedCache(
            self.cache, policy, lambda *_: None, monotonic=lambda: self.clock, sleep=self.sleep)
        with self.assertRaises(urllib.error.HTTPError):
            cache.query(self.requests[0], retries=0, transport=unavailable)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(read_json(self.cache / "budget.json")["used"], 4)


if __name__ == "__main__":
    unittest.main()
