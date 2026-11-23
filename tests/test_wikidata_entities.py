import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from exposurelab.io import atomic_json, digest, file_digest, read_json, write_jsonl
import natural.wikidata_entities as entity_module
from natural.wikidata_entities import acquire_batch, load_reused_batch, retry_delay
from natural.wikidata_query import normalize_entities


class WikidataEntityAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / "batch"

    def test_maxlag_is_archived_waited_and_never_labeled_missing(self):
        success = {"entities": {"Q1": {"id": "Q1", "type": "item", "lastrevid": 1,
                                       "modified": "2026-10-26T00:00:00Z", "claims": {}}}}
        responses = iter([
            (200, {"Retry-After": "1000"}, json.dumps({"error": {"code": "maxlag"}}).encode()),
            (200, {}, json.dumps(success).encode()),
        ])
        waits = []
        records = acquire_batch(["Q1"], self.folder, deadline=10000, monotonic=lambda: 0,
                                sleep=waits.append, transport=lambda _: next(responses))
        self.assertEqual(waits, [1000.0])
        self.assertEqual(records["Q1"]["status"], "retrieved_current_wikidata_entity")
        self.assertEqual(read_json(self.folder / "attempt-01.json")["status"], "service_backpressure")
        self.assertEqual(read_json(self.folder / "attempt-02.json")["status"], "validated_entity_response")
        self.assertEqual(records["Q1"]["acquisition"]["response_sha256"],
                         read_json(self.folder / "attempt-02.json")["response_sha256"])

    def test_wall_limit_preserves_busy_response_without_retry(self):
        def response(_):
            return 429, {"retry-after": "1000"}, b"busy"
        with self.assertRaisesRegex(RuntimeError, "remaining attempt or wall"):
            acquire_batch(["Q1"], self.folder, deadline=100, monotonic=lambda: 0,
                          transport=response, sleep=lambda _: self.fail("No retry fits."))
        self.assertEqual((self.folder / "attempt-01.response").read_bytes(), b"busy")
        self.assertFalse((self.folder / "attempt-02.json").exists())

    def test_api_errors_and_incomplete_entity_sets_cannot_complete(self):
        for index, body in enumerate([{"error": {"code": "badvalue"}}, {"entities": {}}]):
            with self.subTest(body=body), self.assertRaises(ValueError):
                acquire_batch(["Q1"], self.folder / str(index), deadline=100, monotonic=lambda: 0,
                              transport=lambda _: (200, {}, json.dumps(body).encode()))

    def test_existing_batch_cannot_restart_and_unknown_errors_are_not_retryable(self):
        self.folder.mkdir()
        with self.assertRaises(FileExistsError):
            acquire_batch(["Q1"], self.folder, deadline=100,
                          transport=lambda _: self.fail("No duplicate attempt."))
        self.assertIsNone(retry_delay({}, {"error": {"code": "badvalue"}}, 200))
        self.assertEqual(retry_delay({}, None, 503), 60.0)

    def test_reuse_reconstructs_exact_revision_and_rejects_changed_bytes_or_ids(self):
        body = {"entities": {"Q1": {"id": "Q1", "type": "item", "lastrevid": 12,
                                    "modified": "2026-10-26T00:00:00Z", "claims": {}}}}
        entities = acquire_batch(
            ["Q1"], self.folder, deadline=100, monotonic=lambda: 0,
            transport=lambda _: (200, {}, json.dumps(body).encode()))
        metadata = self.folder / "attempt-01.json"
        raw = self.folder / "attempt-01.response"
        spec = {"metadata_path": str(metadata), "response_path": str(raw),
                "metadata_sha256": file_digest(metadata), "response_sha256": file_digest(raw),
                "entity_record_sha256": {key: digest(value) for key, value in entities.items()}}
        self.assertEqual(load_reused_batch(spec, ["Q1"], self.folder / "reuse"), entities)
        with self.assertRaisesRegex(ValueError, "exact IDs"):
            load_reused_batch(spec, ["Q2"], self.folder / "wrong-ids")
        with self.assertRaisesRegex(ValueError, "previously saved revisions"):
            load_reused_batch({**spec, "entity_record_sha256": {"Q1": "bad"}},
                              ["Q1"], self.folder / "wrong-record")
        raw.write_bytes(raw.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_reused_batch(spec, ["Q1"], self.folder / "changed")

    def test_service_wait_floor_and_global_budget_prevent_extra_network_requests(self):
        waits, calls, quota = [], [], []
        def transport(request):
            calls.append(request)
            return 503, {}, b"busy"
        def before_request():
            if quota:
                raise RuntimeError("global budget")
            quota.append(1)
        with self.assertRaisesRegex(RuntimeError, "global budget"):
            acquire_batch(["Q1"], self.folder, deadline=2000, monotonic=lambda: 0,
                          transport=transport, sleep=waits.append, maximum_attempts=6,
                          minimum_backoff_seconds=300, before_request=before_request)
        self.assertEqual(waits, [300])
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.folder / "attempt-02.json").exists())

    def test_reuse_rejects_backpressure_even_with_a_pinned_record(self):
        metadata = self.folder / "attempt-01.json"
        raw = self.folder / "attempt-01.response"
        with self.assertRaises(RuntimeError):
            acquire_batch(["Q1"], self.folder, deadline=100, monotonic=lambda: 0,
                          transport=lambda _: (503, {}, b"busy"), maximum_attempts=1)
        spec = {"metadata_path": str(metadata), "response_path": str(raw),
                "metadata_sha256": file_digest(metadata), "response_sha256": file_digest(raw)}
        with self.assertRaisesRegex(ValueError, "successful response"):
            load_reused_batch(spec, ["Q1"], self.folder / "reuse")

    def run_cli(self, mode, values):
        source = Path(self.temp.name) / ("source.jsonl" if mode == "--candidates" else "ids.json")
        if mode == "--candidates":
            write_jsonl(source, values)
        else:
            atomic_json(source, values)
        policy = Path(self.temp.name) / "policy.json"
        atomic_json(policy, {
            ("candidates_sha256" if mode == "--candidates" else "entity_ids_sha256"): file_digest(source),
            "processor_sha256": file_digest(Path(entity_module.__file__)),
            "query_module_sha256": file_digest(Path(entity_module.__file__).with_name("wikidata_query.py")),
            "batch_size": 50, "maximum_entities": 50, "maximum_attempts_per_batch": 1,
            "maximum_requests": 1, "minimum_request_interval_seconds": 5, "maximum_wall_seconds": 120,
        })
        output = Path(self.temp.name) / "execution"

        def acquire(ids, folder, **kwargs):
            kwargs["before_request"]()
            return normalize_entities({"entities": {
                item: {"id": item, "type": "item", "lastrevid": 12,
                       "modified": "2026-10-27T00:00:00Z", "claims": {}} for item in ids}}, ids)

        with patch.object(entity_module, "acquire_batch", side_effect=acquire), patch(
                "sys.argv", ["wikidata_entities", mode, str(source),
                             "--policy", str(policy), "--output", str(output)]):
            entity_module.main()
        return output

    def test_id_only_acquisition_does_not_construct_candidate_triples(self):
        output = self.run_cli("--entity-ids", ["Q2", "Q1"])
        complete = read_json(output / "complete.json")
        self.assertEqual(complete["status"], "current_entity_inventory_complete_validation_pending")
        self.assertEqual(complete["entities"], 2)
        self.assertEqual(complete["new_requests"], 1)
        self.assertEqual(complete["source_entity_ids_sha256"],
                         file_digest(Path(self.temp.name) / "ids.json"))
        self.assertFalse((output / "candidates.jsonl").exists())

    def test_id_only_repeated_ids_fail_before_output_or_requests(self):
        with self.assertRaisesRegex(ValueError, "unique list"):
            self.run_cli("--entity-ids", ["Q1", "Q1"])
        self.assertFalse((Path(self.temp.name) / "execution").exists())

    def test_candidate_mode_preserves_frame_completion_contract(self):
        output = self.run_cli("--candidates", [
            {"candidate_id": "P19:Q1:Q2", "subject_id": "Q1", "property_id": "P19", "object_id": "Q2"}])
        complete = read_json(output / "complete.json")
        self.assertEqual(complete["status"], "current_entity_frame_complete_validation_pending")
        self.assertEqual(complete["candidates"], 1)
        self.assertEqual(complete["source_candidates_sha256"],
                         file_digest(Path(self.temp.name) / "source.jsonl"))
        self.assertEqual(complete["candidates_sha256"], file_digest(output / "candidates.jsonl"))


if __name__ == "__main__":
    unittest.main()
