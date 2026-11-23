"""Resumable, bounded historical-reference retrieval for a fixed candidate sample."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.wikidata_history import (
    HistoricalCache, ServiceBusy, candidate_reference, historical_request, normalize,
)


def select(candidates, per_relation, seed):
    groups = defaultdict(list)
    for row in candidates:
        groups[row["relation"]].append(row)
    if per_relation < 1 or any(len(group) < per_relation for group in groups.values()):
        raise ValueError("Insufficient candidate coverage.")
    return [row for _, group in sorted(groups.items())
            for row in sorted(group, key=lambda x: digest([seed, x["candidate_id"]]))[:per_relation]]


def retrieve(args, policy, selected, state):
    started = time.monotonic()
    rest = policy.get("route") == "rest_history"
    if rest:
        from natural.wikidata_rest_history import RestHistoryCache
        cache = RestHistoryCache(args.cache, budget=policy["request_budget"],
                                 interval=policy["minimum_request_interval_seconds"],
                                 maximum_pages=policy["maximum_history_pages"])
    else:
        cache = HistoricalCache(args.cache, budget=policy["request_budget"],
                                interval=policy["minimum_request_interval_seconds"])
    entity_dir = args.output / "entities"
    entity_dir.mkdir(exist_ok=True)
    reference = policy["reference_time"]

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(args.output / "state.json", state)

    def resolve(item_id):
        path = entity_dir / (item_id + ".json")
        request = historical_request(item_id, reference)
        def fetch(remaining):
            if rest:
                return cache.historical(
                    item_id, reference,
                    maximum_seconds=min(policy.get("maximum_entity_seconds", 300), remaining - 10))
            source = cache.query(request)
            return {**normalize(request, source["response"]),
                    "cache_response_sha256": source["response_sha256"]}
        if path.exists():
            record = read_json(path)
            # Cached normalized files are derivative; verify against their source.
            expected = fetch(policy["maximum_wall_seconds"] - (time.monotonic() - started))
            if record != expected:
                raise ValueError("Normalized historical record differs from its cached source.")
            return record
        attempts = 0
        while True:
            remaining = policy["maximum_wall_seconds"] - (time.monotonic() - started)
            if remaining < 70:
                raise TimeoutError("Historical retrieval reached its wall-time bound.")
            try:
                state.update(status="retrieving", item_id=item_id)
                save()
                record = fetch(remaining)
                atomic_json(path, record)
                return record
            except ServiceBusy as error:
                attempts += 1
                if attempts >= policy["maximum_busy_responses_per_entity"]:
                    raise
                delay = min(error.retry_after, remaining)
                if delay >= remaining - 10:
                    raise TimeoutError("Service backoff exceeds the remaining retrieval time.") from error
                state.update(status="waiting_for_service_backoff", item_id=item_id,
                             busy_responses=attempts, retry_after_seconds=delay,
                             service_message=str(error))
                save()
                # This is the background worker's backoff; the caller need not
                # block its interaction loop while the service is unavailable.
                time.sleep(delay)

    rows = []
    try:
        for candidate in selected:
            subject = resolve(candidate["subject_id"])
            objects = set(candidate["source_objects"]) | {candidate["object_id"]}
            if subject["status"] == "retrieved_historical_item":
                statements = subject["entity"].get("claims", {}).get(candidate["property_id"], [])
                for statement in statements:
                    snak = statement["mainsnak"]
                    value = snak.get("datavalue", {}).get("value", {})
                    if (snak.get("datatype") == "wikibase-item" and isinstance(value, dict)
                            and value.get("entity-type") == "item"):
                        objects.add(value["id"])
            if len(objects) > policy["maximum_objects_per_subject"]:
                # Do not silently truncate an unusually multi-valued relation.
                row = {**candidate, "status": "object_budget_requires_review",
                       "object_count": len(objects), "subject_reference": subject["status"]}
            else:
                references = {obj: resolve(obj) for obj in sorted(objects)}
                row = candidate_reference(candidate, subject, references)
            atomic_json(args.output / "candidates" / (candidate["candidate_id"].replace(":", "_") + ".json"), row)
            rows.append(row)
            state.update(status="retrieving", completed=len(rows))
            save()
        write_jsonl(args.output / "references.jsonl", rows)
        atomic_json(args.output / "complete.json", {
            "status": "reference_evidence_retrieved_semantic_validation_pending",
            "identity_sha256": file_digest(args.output / "identity.json"),
            "references_sha256": file_digest(args.output / "references.jsonl"),
            "candidates": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
        })
        state.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        save()
    except BaseException as error:
        state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}")
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "policy", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    policy, manifest = read_json(args.policy), read_json(args.candidates / "manifest.json")
    checks = {
        args.candidates / "manifest.json": policy["candidate_manifest_sha256"],
        args.candidates / "candidates.jsonl": manifest["candidates_sha256"],
        Path(__file__): policy["processor_sha256"],
        Path(__file__).with_name(
            "wikidata_rest_history.py" if policy.get("route") == "rest_history"
            else "wikidata_history.py"): policy["client_sha256"],
    }
    if policy.get("support_sha256"):
        checks[Path(__file__).with_name("wikidata_history.py")] = policy["support_sha256"]
    if any(file_digest(path) != expected for path, expected in checks.items()):
        raise ValueError("Frozen source/candidate identity changed.")
    selected = select(read_jsonl(args.candidates / "candidates.jsonl"),
                      policy["candidates_per_relation"], policy["selection_seed"])
    if Counter(r["relation"] for r in selected) != {
            key: policy["candidates_per_relation"] for key in policy["relations"]}:
        raise ValueError("Selection did not cover the required relations.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "candidates").mkdir(exist_ok=True)
    with (args.output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"policy_sha256": file_digest(args.policy),
                    "candidate_manifest_sha256": file_digest(args.candidates / "manifest.json")}
        if (args.output / "identity.json").exists():
            if read_json(args.output / "identity.json") != identity:
                raise ValueError("A previous attempt has different scientific inputs.")
        atomic_json(args.output / "identity.json", identity)
        write_jsonl(args.output / "selected-candidates.jsonl", selected)
        state = {"status": "starting", "pid": os.getpid(), "completed": 0, "total": len(selected),
                 "started_at": datetime.now(timezone.utc).isoformat()}
        retrieve(args, policy, selected, state)


if __name__ == "__main__":
    main()
