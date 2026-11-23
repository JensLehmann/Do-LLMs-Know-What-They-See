"""Archive bounded batches of current Wikidata entity metadata and statements."""

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.wikidata_dump import ITEM
from natural.wikidata_query import attach_statements, entity_request, normalize_entities

ENDPOINT = "https://www.wikidata.org/w/api.php"
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def fetch(request):
    wire = urllib.request.Request(
        ENDPOINT + "?" + urllib.parse.urlencode(request),
        headers={"User-Agent": "Wikidata-entity-research/1.0", "Accept": "application/json"})
    try:
        connection = urllib.request.urlopen(wire, timeout=60)
    except urllib.error.HTTPError as error:
        connection = error
    with connection:
        raw = connection.read(MAX_RESPONSE_BYTES + 1)
        return connection.status, dict(connection.headers), raw


def retry_delay(headers, response, status):
    """Only explicit service backpressure is retryable; never infer missing data."""
    error = response.get("error", {}) if isinstance(response, dict) else {}
    if status not in {429, 503} and error.get("code") not in {"maxlag", "ratelimited", "readonly"}:
        return None
    value = next((v for k, v in headers.items() if k.lower() == "retry-after"), None)
    if value is None:
        return 60.0
    try:
        delay = float(value)
    except ValueError:
        delay = parsedate_to_datetime(value).timestamp() - time.time()
    return max(60.0, delay)


def acquire_batch(item_ids, folder, *, deadline, maximum_attempts=3, transport=fetch,
                  sleep=time.sleep, monotonic=time.monotonic,
                  minimum_backoff_seconds=60, before_request=lambda: None):
    request = entity_request(item_ids)
    folder.mkdir(parents=True, exist_ok=False)
    for attempt in range(maximum_attempts):
        if monotonic() + 65 >= deadline:
            raise TimeoutError("No new request fits within the remaining wall budget.")
        before_request()
        prefix = folder / f"attempt-{attempt + 1:02d}"
        metadata_path = prefix.with_suffix(".json")
        record = {
            "status": "request_started", "endpoint": ENDPOINT, "request": request,
            "request_sha256": digest(request), "started_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(metadata_path, record)
        status, headers, raw = transport(request)
        raw_path = prefix.with_suffix(".response")
        raw_path.write_bytes(raw)
        record.update(http_status=status, headers=headers, response_bytes=len(raw),
                      response_sha256=sha256(raw).hexdigest(), response_file=raw_path.name,
                      received_at=datetime.now(timezone.utc).isoformat(), status="response_archived")
        atomic_json(metadata_path, record)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("Response exceeds the declared byte bound; archived prefix is incomplete.")
        try:
            response = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            response = None
        delay = retry_delay(headers, response, status)
        if delay is not None:
            delay = max(delay, minimum_backoff_seconds)
            record.update(status="service_backpressure", retry_after_seconds=delay)
            atomic_json(metadata_path, record)
            if attempt + 1 == maximum_attempts or monotonic() + delay + 65 >= deadline:
                raise RuntimeError("Service backpressure exceeds the remaining attempt or wall budget.")
            sleep(delay)
            continue
        if status != 200 or not isinstance(response, dict):
            raise ValueError("Non-successful or non-JSON entity response; no entities inferred.")
        entities = normalize_entities(response, item_ids)
        for entity in entities.values():
            entity["acquisition"] = {
                "endpoint": ENDPOINT, "request_sha256": digest(request),
                "response_sha256": record["response_sha256"], "received_at": record["received_at"],
            }
        record.update(status="validated_entity_response", entities=len(entities))
        atomic_json(metadata_path, record)
        return entities
    raise ValueError("A positive maximum_attempts value is required.")


def load_reused_batch(specification, item_ids, output):
    """Reconstruct a pinned successful response, preserving its original revision."""
    metadata_path = Path(specification["metadata_path"])
    raw_path = Path(specification["response_path"])
    if (file_digest(metadata_path) != specification["metadata_sha256"]
            or file_digest(raw_path) != specification["response_sha256"]):
        raise ValueError("Archived batch changed before reuse.")
    record = read_json(metadata_path)
    request = entity_request(item_ids)
    if (record["status"] != "validated_entity_response"
            or record["http_status"] != 200 or record["endpoint"] != ENDPOINT
            or record["request"] != request
            or record["request_sha256"] != digest(request)
            or record["response_sha256"] != specification["response_sha256"]):
        raise ValueError("Only a complete successful response for these exact IDs can be reused.")
    raw = raw_path.read_bytes()
    if len(raw) > MAX_RESPONSE_BYTES or len(raw) != record["response_bytes"]:
        raise ValueError("Reused response byte count differs.")
    entities = normalize_entities(json.loads(raw), item_ids)
    for entity in entities.values():
        entity["acquisition"] = {
            "endpoint": ENDPOINT, "request_sha256": digest(request),
            "response_sha256": record["response_sha256"], "received_at": record["received_at"],
        }
    if {key: digest(value) for key, value in entities.items()} != specification["entity_record_sha256"]:
        raise ValueError("Reconstructed records differ from the previously saved revisions.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "source-metadata.json").write_bytes(metadata_path.read_bytes())
    (output / "source-response.json").write_bytes(raw)
    atomic_json(output / "reuse.json", specification)
    return entities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--candidates", type=Path)
    source.add_argument("--entity-ids", type=Path,
                        help="Pinned JSON list for additional identities; no artificial triples.")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    input_path = args.candidates or args.entity_ids
    input_key = "candidates_sha256" if args.candidates else "entity_ids_sha256"
    if (file_digest(input_path) != policy[input_key]
            or file_digest(Path(__file__)) != policy["processor_sha256"]
            or file_digest(Path(__file__).with_name("wikidata_query.py")) != policy["query_module_sha256"]):
        raise ValueError("Candidate frame or acquisition code differs from the frozen policy.")
    candidates = None
    if args.candidates:
        candidates = list(read_jsonl(args.candidates))
        if len({c["candidate_id"] for c in candidates}) != len(candidates) or not candidates:
            raise ValueError("A nonempty unique candidate frame is required.")
        item_ids = sorted({row[role + "_id"] for row in candidates for role in ("subject", "object")})
    else:
        item_ids = read_json(args.entity_ids)
        if (not isinstance(item_ids, list) or not item_ids
                or any(not isinstance(item, str) or not ITEM.fullmatch(item) for item in item_ids)
                or len(set(item_ids)) != len(item_ids)):
            raise ValueError("A nonempty unique list of explicit Wikidata item IDs is required.")
        item_ids = sorted(item_ids)
    batch_size = policy["batch_size"]
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 50:
        raise ValueError("Batch size must be an integer between one and fifty.")
    batches = [item_ids[i:i + batch_size] for i in range(0, len(item_ids), batch_size)]
    reused = policy.get("reuse_batches", {})
    if any(str(index) not in {str(i) for i in range(len(batches))} for index in reused):
        raise ValueError("Reused batch is outside this candidate frame.")
    if (not 1 <= batch_size <= 50 or len(item_ids) > policy["maximum_entities"]
            or not 1 <= policy["maximum_attempts_per_batch"] <= 12
            or len(batches) - len(reused) > policy["maximum_requests"]
            or policy["minimum_request_interval_seconds"] < 5
            or policy.get("minimum_backoff_seconds", 60) < 60
            or not 120 <= policy["maximum_wall_seconds"] <= 14400):
        raise ValueError("Invalid or exceeded acquisition bounds.")
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "policy.json", policy)
    state = {
        "status": "starting", "pid": os.getpid(), "policy_sha256": file_digest(args.policy),
        "started_at": datetime.now(timezone.utc).isoformat(), "batches": len(batches),
        "completed_batches": 0, "entities": 0, "new_requests": 0, "reused_batches": 0,
    }

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(args.output / "state.json", state)

    save()
    entities = {}
    deadline = time.monotonic() + policy["maximum_wall_seconds"]

    def before_request():
        if state["new_requests"] >= policy["maximum_requests"]:
            raise RuntimeError("Global request budget exhausted; preserve successful batches.")
        state["new_requests"] += 1
        save()

    try:
        for position, ids in enumerate(batches):
            if str(position) in reused:
                records = load_reused_batch(
                    reused[str(position)], ids, args.output / "reused" / f"batch-{position:04d}")
                state["reused_batches"] += 1
            else:
                if position:
                    time.sleep(policy["minimum_request_interval_seconds"])
                state.update(status="retrieving", batch=position)
                save()
                records = acquire_batch(
                    ids, args.output / "batches" / f"batch-{position:04d}", deadline=deadline,
                    maximum_attempts=policy["maximum_attempts_per_batch"],
                    minimum_backoff_seconds=policy.get("minimum_backoff_seconds", 60),
                    before_request=before_request)
            for item, record in records.items():
                atomic_json(args.output / "entities" / (item + ".json"), record)
            entities.update(records)
            state.update(completed_batches=position + 1, entities=len(entities))
            save()
        write_jsonl(args.output / "entities.jsonl", (entities[item] for item in item_ids))
        completed = {
            "status": "current_entity_inventory_complete_validation_pending",
            "policy_sha256": file_digest(args.policy), "entities": len(entities),
            "source_" + input_key: file_digest(input_path),
            "entities_sha256": file_digest(args.output / "entities.jsonl"),
            "new_requests": state["new_requests"], "reused_batches": state["reused_batches"],
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "meaning": "Archived current entity revisions; membership is not claim truth or corpus exposure.",
        }
        if candidates is not None:
            reconciled = [attach_statements(row, entities) for row in candidates]
            write_jsonl(args.output / "candidates.jsonl", reconciled)
            completed.update(status="current_entity_frame_complete_validation_pending",
                             candidates=len(candidates),
                             candidates_sha256=file_digest(args.output / "candidates.jsonl"))
        atomic_json(args.output / "complete.json", completed)
        state.update(status="complete")
        save()
    except BaseException as error:
        state.update(status="stopped_requires_review", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
