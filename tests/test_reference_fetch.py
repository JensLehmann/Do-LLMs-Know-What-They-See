import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from exposurelab.io import digest, file_digest
from natural.reference_fetch import capture, collect, should_stop, validate_plan


POLICY = {
    "max_requests": 77, "minimum_interval_seconds": 2, "timeout_seconds": 45,
    "max_response_bytes": 1024, "allowed_hosts": ["api.crossref.org", "pub.orcid.org"],
    "user_agent": "ReferenceResearchBot/1.0",
}
URL = "https://api.crossref.org/v1/works/10.1/example"


class Reply(io.BytesIO):
    code = 200
    headers = {"Content-Type": "application/json"}

    def geturl(self):
        return URL


class ReferenceFetchTests(unittest.TestCase):
    def test_exact_response_bytes_and_request_identity_are_retained(self):
        body = b'{"message": {"title": ["A reference"]}}'
        class Opener:
            def open(self, request, timeout):
                self.request = request
                return Reply(body)
        opener = Opener()
        record, received = capture(URL, POLICY, opener)
        self.assertEqual(received, body)
        self.assertEqual(opener.request.full_url, URL)
        self.assertEqual(record["body_sha256"], hashlib.sha256(body).hexdigest())
        self.assertTrue(record["json_valid"])
        self.assertFalse(should_stop(record))

    def test_service_limit_is_saved_and_stops_before_second_request(self):
        row = {"url": URL, "url_sha256": digest(URL), "memberships": [{"candidate_id": "c"}]}
        second = dict(row, url=URL + "2", url_sha256=digest(URL + "2"))
        class Opener:
            calls = 0
            def open(self, request, timeout):
                self.calls += 1
                raise HTTPError(URL, 429, "Slow down", {"Retry-After": "90"}, io.BytesIO(b"slow"))
        opener = Opener()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, policy = root / "plan", root / "policy"
            plan.write_text("\n".join(json.dumps(r) for r in [row, second]))
            policy.write_text(json.dumps(POLICY))
            with patch("natural.reference_fetch.build_opener", return_value=opener):
                state = collect(plan, file_digest(plan), policy, root / "out")
            response = root / "out/responses/000"
            self.assertEqual((response / "body").read_bytes(), b"slow")
            self.assertEqual(json.loads((response / "request.json").read_text()), row)
            self.assertEqual(state["attempted"], 1)
            self.assertEqual(opener.calls, 1)
            self.assertEqual(state["status"], "stopped_for_inspection_preserve_all_attempts")

    def test_oversize_or_transport_failure_does_not_become_absence(self):
        class Opener:
            def open(self, request, timeout):
                return Reply(b"x" * 2048)
        record, body = capture(URL, POLICY, Opener())
        self.assertEqual(len(body), 1025)
        self.assertFalse(record["body_complete"])
        self.assertTrue(should_stop(record))
        class Broken:
            def open(self, request, timeout):
                raise TimeoutError("read timed out")
        record, _ = capture(URL, POLICY, Broken())
        self.assertEqual(record["status"], "retrieval_error")
        self.assertTrue(should_stop(record))

    def test_scope_and_identity_cannot_silently_change(self):
        row = {"url": URL, "url_sha256": digest(URL), "memberships": ["reference"]}
        validate_plan([row], POLICY)
        for url in ["http://api.crossref.org/works/1",
                    "https://pub.orcid.org@other.example/1", URL + "#fragment"]:
            with self.assertRaises(ValueError):
                validate_plan([dict(row, url=url, url_sha256=digest(url))], POLICY)
        with self.assertRaises(ValueError):
            validate_plan([dict(row, url_sha256="wrong")], POLICY)
        with self.assertRaises(ValueError):
            validate_plan([row, row], POLICY)


if __name__ == "__main__":
    unittest.main()
