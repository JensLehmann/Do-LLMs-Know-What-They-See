from unittest.mock import patch
import unittest

from natural.cited_web_capture import (
    SourceDeadline, allowed_url, bounded_process, capture, halt_host, public_addresses,
)


class CitedWebCaptureTests(unittest.TestCase):
    def test_request_deadline_is_not_an_oserror_and_parent_stops_a_stalled_worker(self):
        import subprocess
        import sys
        import time

        self.assertFalse(issubclass(SourceDeadline, OSError))
        started = time.monotonic()
        result = bounded_process(
            [sys.executable, "-c", "import time; time.sleep(20)"], seconds=.1,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.assertTrue(result["deadline_exceeded"])
        self.assertNotEqual(result["returncode"], 0)
        self.assertLess(time.monotonic() - started, 5)

    def test_credentials_non_https_unlisted_hosts_and_contact_dependent_hosts_are_rejected(self):
        self.assertEqual(allowed_url("https://example.org/source", {"example.org"}), "example.org")
        for url in ("http://example.org/source", "https://name:secret@example.org/source",
                    "https://other.org/source", "https://example.org:8443/source",
                    "https://example.org/source#section", "https://www.sec.gov/source",
                    "https://en.wikipedia.org/source"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                allowed_url(url, {"example.org", "www.sec.gov", "en.wikipedia.org"})

    def test_mixed_private_public_dns_answer_is_rejected(self):
        public = [(2, 1, 6, "", ("93.184.216.34", 443))]
        with patch("natural.cited_web_capture.socket.getaddrinfo", return_value=public):
            self.assertEqual(public_addresses("example.org"), ["93.184.216.34"])
        with patch("natural.cited_web_capture.socket.getaddrinfo",
                   return_value=public + [(2, 1, 6, "", ("127.0.0.1", 443))]):
            with self.assertRaises(ValueError):
                public_addresses("example.org")

    def test_access_and_rate_limits_halt_host_without_retry(self):
        for code in (401, 403, 429, 500, 503):
            self.assertTrue(halt_host({"status": "response_captured", "http_status": code}))
        for code in (200, 301, 302, 404):
            self.assertFalse(halt_host({"status": "response_captured", "http_status": code}))
        self.assertTrue(halt_host({"status": "retrieval_error"}))

    def test_plain_response_keeps_bytes_and_redirect_identity_is_not_substituted(self):
        from unittest.mock import MagicMock
        response = MagicMock()
        response.code = 200
        response.geturl.return_value = "https://example.org/source"
        response.headers.items.return_value = [("Content-Type", "text/plain")]
        response.read.return_value = b"literal public reference"
        opener = MagicMock()
        opener.open.return_value = response
        policy = {"allowed_hosts": ["example.org"], "user_agent": "ReferenceResearchBot/1.0",
                  "timeout_seconds": 5, "max_response_bytes": 1024}
        with patch("natural.cited_web_capture.public_addresses", return_value=["93.184.216.34"]):
            record, body = capture("https://example.org/source", policy, opener)
            self.assertEqual(body, b"literal public reference")
            self.assertEqual(record["status"], "response_captured")
            response.geturl.return_value = "https://example.org/login"
            record, body = capture("https://example.org/source", policy, opener)
            self.assertEqual(record["status"], "retrieval_error")
            self.assertEqual(body, b"")


if __name__ == "__main__":
    unittest.main()
