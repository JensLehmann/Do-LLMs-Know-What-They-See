"""Capture exact cited public HTTPS pages without credentials or redirect following."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import ipaddress
import json
import os
import signal
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener

from exposurelab.io import atomic_json, digest, file_digest, read_jsonl
from natural.reference_fetch import PreserveRedirect


class SourceDeadline(Exception):
    """A deadline must not be swallowed by socket.create_connection's OSError handler."""


def bounded_process(command, *, seconds, stdout, stderr):
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                               start_new_session=True)
    try:
        process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
        return {"pid": process.pid, "returncode": process.returncode, "deadline_exceeded": True}
    return {"pid": process.pid, "returncode": process.returncode, "deadline_exceeded": False}


def allowed_url(url, hosts):
    parsed = urlsplit(url)
    blocked = ("wikimedia.org", "wikipedia.org", "wikidata.org", "sec.gov")
    if (parsed.scheme != "https" or parsed.hostname not in hosts
            or parsed.port not in (None, 443) or parsed.username is not None
            or parsed.password is not None or parsed.fragment
            or any(parsed.hostname == suffix or parsed.hostname.endswith("." + suffix)
                   for suffix in blocked)):
        raise ValueError("URL is outside the exact public HTTPS reference scope.")
    return parsed.hostname


def public_addresses(host):
    addresses = sorted({entry[4][0] for entry in socket.getaddrinfo(
        host, 443, type=socket.SOCK_STREAM)})
    if not addresses or any(not ipaddress.ip_address(value).is_global for value in addresses):
        raise ValueError("The cited hostname did not resolve exclusively to public addresses.")
    return addresses


def halt_host(record):
    code = record.get("http_status")
    return (record["status"] != "response_captured" or code in {401, 403, 429}
            or (isinstance(code, int) and code >= 500))


def capture(url, policy, opener):
    host = allowed_url(url, set(policy["allowed_hosts"]))
    headers = {
        "User-Agent": policy["user_agent"],
        "Accept": "text/html,application/xhtml+xml,application/pdf,application/json,text/plain;q=0.9,*/*;q=0.5",
        "Accept-Encoding": "identity",
    }
    record = {"url": url, "host": host, "request_headers": headers,
              "started_at": datetime.now(timezone.utc).isoformat()}
    response, body = None, b""

    def timeout(signum, frame):
        raise SourceDeadline("The complete source request exceeded its wall-clock limit.")

    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, policy["timeout_seconds"])
    try:
        record["resolved_public_addresses"] = public_addresses(host)
        try:
            response = opener.open(Request(url, headers=headers), timeout=policy["timeout_seconds"])
        except HTTPError as error:
            response = error
        record.update(http_status=response.code, response_url=response.geturl(),
                      response_headers=list(response.headers.items()))
        if response.geturl() != url:
            raise ValueError("Redirected source identity was substituted without a recorded response.")
        body = response.read(policy["max_response_bytes"] + 1)
        record["body_complete"] = len(body) <= policy["max_response_bytes"]
        record["status"] = "response_captured" if record["body_complete"] else "response_size_bound_reached"
    except Exception as error:
        record.update(status="retrieval_error", error=repr(error), body_complete=False)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if response is not None:
            response.close()
    record.update(received_at=datetime.now(timezone.utc).isoformat(), body_bytes=len(body),
                  body_sha256=hashlib.sha256(body).hexdigest(),
                  interpretation="Retrieved reference bytes only; no factual or answer-set validation.")
    return record, body


def isolated_capture(url, policy, attempt):
    """The parent enforces the deadline even if a native networking call stalls."""
    config = attempt / "worker-config.json"
    atomic_json(config, {"url": url, "policy": policy})
    started = datetime.now(timezone.utc).isoformat()
    with (attempt / "worker.log").open("x") as log:
        result = bounded_process(
            [sys.executable, "-m", "natural.cited_web_capture", "--single-request-config", str(config)],
            seconds=policy["timeout_seconds"], stdout=log, stderr=subprocess.STDOUT)
    body_path, record_path = attempt / "worker-body", attempt / "worker-response.json"
    body = body_path.read_bytes() if body_path.exists() else b""
    if result["deadline_exceeded"] or result["returncode"] != 0:
        record = {
            "url": url, "host": urlsplit(url).hostname, "started_at": started,
            "received_at": datetime.now(timezone.utc).isoformat(), "body_complete": False,
            "status": "isolated_request_deadline_exceeded" if result["deadline_exceeded"] else "isolated_request_failed",
            "body_bytes": len(body), "body_sha256": hashlib.sha256(body).hexdigest(),
            "interpretation": "Incomplete source attempt retained; no request retry or factual inference.",
        }
    else:
        record = json.loads(record_path.read_text())
        if (record["url"] != url or record["body_bytes"] != len(body)
                or record["body_sha256"] != hashlib.sha256(body).hexdigest()):
            raise ValueError("Isolated source response bytes or identity changed.")
    record["worker"] = result
    return record, body


def collect(policy_path, expected_sha256):
    policy_path = Path(policy_path)
    if file_digest(policy_path) != expected_sha256:
        raise ValueError("The capture policy changed.")
    policy = json.loads(policy_path.read_text())
    if (policy["status"] != "bounded_existing_cited_https_reference_capture"
            or policy["source_sha256"] != file_digest(Path(__file__))
            or policy["max_requests"] > 400 or policy["maximum_seconds"] > 7200
            or policy["minimum_interval_seconds"] < 2
            or not 1 <= policy["timeout_seconds"] <= 45
            or not 1 <= policy["max_response_bytes"] <= 8 * 1024 * 1024
            or policy["user_agent"] != "ReferenceResearchBot/1.0"):
        raise ValueError("The conservative request envelope changed.")
    for path, expected in policy["dependency_files_sha256"].items():
        if file_digest(Path(path)) != expected:
            raise ValueError("A capture dependency changed.")
    plan_path = Path(policy["plan"])
    if file_digest(plan_path) != policy["plan_sha256"]:
        raise ValueError("The cited-source plan changed.")
    plan = list(read_jsonl(plan_path))
    if not plan or len(plan) > policy["max_requests"] or len({r["url"] for r in plan}) != len(plan):
        raise ValueError("An empty, duplicate or oversized source plan is not allowed.")
    for row in plan:
        allowed_url(row["url"], set(policy["allowed_hosts"]))
        if digest(row["url"]) != row["url_sha256"] or not row["memberships"]:
            raise ValueError("Every request requires its exact cited-source provenance.")
    output = Path(policy["output"])
    output.mkdir(exist_ok=False)
    (output / "responses").mkdir()
    state = {
        "status": "collecting_cited_public_https_references", "pid": os.getpid(),
        "policy_sha256": expected_sha256, "plan_sha256": policy["plan_sha256"],
        "source_sha256": policy["source_sha256"], "planned": len(plan), "attempted": 0,
        "skipped": [], "halted_hosts": {}, "started_at": datetime.now(timezone.utc).isoformat(),
    }
    started, last_start = time.monotonic(), None
    try:
        for index, row in enumerate(plan):
            host = urlsplit(row["url"]).hostname
            if time.monotonic() - started + policy["timeout_seconds"] >= policy["maximum_seconds"]:
                state.update(status="capture_time_bound_reached_remaining_sources_unattempted", next_index=index)
                break
            if host in state["halted_hosts"]:
                state["skipped"].append({"index": index, "url": row["url"],
                                         "reason": "prior_auth_rate_limit_server_transport_or_size_failure_on_host"})
                continue
            if last_start is not None:
                time.sleep(max(0, policy["minimum_interval_seconds"] - (time.monotonic() - last_start)))
            attempt = output / "responses" / f"{index:03d}"
            attempt.mkdir()
            atomic_json(attempt / "request.json", row)
            state.update(attempted=state["attempted"] + 1, current_index=index,
                         updated_at=datetime.now(timezone.utc).isoformat())
            atomic_json(output / "state.json", state)
            last_start = time.monotonic()
            record, body = isolated_capture(row["url"], policy, attempt)
            with (attempt / "body").open("xb") as stream:
                stream.write(body)
                stream.flush()
                os.fsync(stream.fileno())
            atomic_json(attempt / "response.json", record)
            # Remove only redundant temporary payloads after the final bytes verify.
            if (attempt / "worker-body").exists():
                if file_digest(attempt / "body") != file_digest(attempt / "worker-body"):
                    raise ValueError("Final captured bytes differ from the worker payload.")
                (attempt / "worker-body").unlink()
            if halt_host(record):
                state["halted_hosts"][host] = str(attempt / "response.json")
        else:
            state["status"] = "capture_pass_complete_all_attempts_and_unavailable_hosts_retained"
    except BaseException as error:
        state.update(status="capture_interrupted_preserve_all_recorded_attempts", error=repr(error))
        raise
    finally:
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "state.json", state)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy")
    parser.add_argument("--policy-sha256")
    parser.add_argument("--single-request-config", type=Path)
    args = parser.parse_args()
    if args.single_request_config:
        config = json.loads(args.single_request_config.read_text())
        if config["policy"]["source_sha256"] != file_digest(Path(__file__)):
            raise ValueError("The isolated capture source changed.")
        record, body = capture(config["url"], config["policy"], build_opener(PreserveRedirect()))
        with (args.single_request_config.parent / "worker-body").open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(args.single_request_config.parent / "worker-response.json", record)
    else:
        if not args.policy or not args.policy_sha256:
            parser.error("Provide policy and its exact hash.")
        print(json.dumps(collect(args.policy, args.policy_sha256)))
