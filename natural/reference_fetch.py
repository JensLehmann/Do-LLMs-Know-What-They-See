"""Capture exact cited public API responses, preserving failures and provenance."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from exposurelab.io import atomic_json, digest, file_digest, read_jsonl


class PreserveRedirect(HTTPRedirectHandler):
    """Record redirects as responses; never silently substitute another source."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate_plan(rows, policy):
    if not rows or len(rows) > policy["max_requests"]:
        raise ValueError("Source plan exceeds its request bound or is empty.")
    if policy["minimum_interval_seconds"] < 2 or policy["timeout_seconds"] <= 0:
        raise ValueError("Require conservative pacing and a positive timeout.")
    if not 1 <= policy["max_response_bytes"] <= 16 * 1024 * 1024:
        raise ValueError("Require a bounded response size.")
    allowed = set(policy["allowed_hosts"])
    if not allowed or allowed - {"pub.orcid.org", "api.crossref.org"}:
        raise ValueError("This collector is scoped to the two public source APIs.")
    seen = set()
    for row in rows:
        url = row["url"]
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or parsed.hostname not in allowed
                or parsed.username is not None or parsed.password is not None
                or parsed.port not in (None, 443) or parsed.fragment):
            raise ValueError("A source URL is outside the exact HTTPS API scope.")
        if url in seen or row["url_sha256"] != digest(url) or not row["memberships"]:
            raise ValueError("Duplicate source, mismatched URL identity, or absent provenance.")
        seen.add(url)


def capture(url, policy, opener):
    """Return raw bytes and metadata; no response establishes factual truth."""
    headers = {
        "User-Agent": policy["user_agent"],
        "Accept": "application/vnd.orcid+json" if urlsplit(url).hostname == "pub.orcid.org"
        else "application/json",
        "Accept-Encoding": "identity",
    }
    record = {
        "url": url, "request_headers": headers,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "request_started",
        "interpretation": "Source retrieval only; claim truth and answer scope remain unvalidated.",
    }
    response = None
    body = b""
    try:
        try:
            response = opener.open(Request(url, headers=headers), timeout=policy["timeout_seconds"])
        except HTTPError as error:
            response = error
        record.update(http_status=response.code, response_url=response.geturl(),
                      response_headers=list(response.headers.items()))
        if response.geturl() != url:
            raise ValueError("A response silently changed the requested URL.")
        body = response.read(policy["max_response_bytes"] + 1)
        record["body_complete"] = len(body) <= policy["max_response_bytes"]
        record["status"] = (
            "response_captured" if record["body_complete"] else "response_size_bound_reached")
        if record["body_complete"]:
            try:
                parsed = json.loads(body)
                record["json_type"] = type(parsed).__name__
                record["json_valid"] = True
            except (ValueError, UnicodeError):
                record["json_valid"] = False
    except Exception as error:
        record.update(status="retrieval_error", error=repr(error))
    finally:
        if response is not None:
            response.close()
    record.update(received_at=datetime.now(timezone.utc).isoformat(),
                  body_bytes=len(body), body_sha256=hashlib.sha256(body).hexdigest())
    return record, body


def should_stop(record):
    code = record.get("http_status")
    return (record["status"] != "response_captured" or code in {401, 403, 429}
            or (isinstance(code, int) and code >= 500))


def collect(plan_path, expected_hash, policy_path, output):
    plan_path, policy_path, output = map(Path, (plan_path, policy_path, output))
    if file_digest(plan_path) != expected_hash:
        raise ValueError("Source plan bytes changed.")
    rows, policy = list(read_jsonl(plan_path)), json.loads(policy_path.read_text())
    validate_plan(rows, policy)
    output.mkdir(exist_ok=False)
    (output / "responses").mkdir()
    state = {
        "status": "collecting_exact_public_api_sources", "pid": os.getpid(),
        "plan_sha256": expected_hash, "policy_sha256": file_digest(policy_path),
        "source_sha256": file_digest(Path(__file__)), "planned": len(rows), "attempted": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    opener = build_opener(PreserveRedirect())
    last_start = None
    atomic_json(output / "state.json", state)
    try:
        for index, row in enumerate(rows):
            if last_start is not None:
                time.sleep(max(0, policy["minimum_interval_seconds"] - (time.monotonic() - last_start)))
            # A durable intent prevents a crashed request from disappearing from the audit trail.
            attempt = output / "responses" / f"{index:03d}"
            attempt.mkdir()
            atomic_json(attempt / "request.json", row)
            state.update(attempted=index + 1, current_url=row["url"],
                         updated_at=datetime.now(timezone.utc).isoformat())
            atomic_json(output / "state.json", state)
            last_start = time.monotonic()
            record, body = capture(row["url"], policy, opener)
            with (attempt / "body").open("xb") as target:
                target.write(body)
                target.flush()
                os.fsync(target.fileno())
            atomic_json(attempt / "response.json", record)
            if should_stop(record):
                state.update(status="stopped_for_inspection_preserve_all_attempts",
                             stop_response=str(attempt / "response.json"))
                break
        else:
            state["status"] = "all_planned_sources_attempted_fact_validation_pending"
    except BaseException as error:
        state.update(status="collector_error_inspect_existing_attempts", error=repr(error))
        raise
    finally:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "state.json", state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.plan, args.expected_plan_sha256, args.policy, args.output)))
