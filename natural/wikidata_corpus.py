"""Retrieve literal corpus evidence for a fixed historical Wikidata sample.

All candidates remain in the frame, including unavailable references and names.
This is retrieval feasibility, not validated entity matching or fact exposure.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.corpus import CorpusCache, make_request
from natural.corpus_sample import summarize
from natural.wikidata_history import english_context_label


def entity_surface(item_id, record, reference_time, index):
    if record is None:
        return {"status": "unavailable_historical_record", "item_id": item_id}
    if record.get("item_id") != item_id or record.get("reference_time") != reference_time:
        raise ValueError("Historical name belongs to a different entity or date.")
    base = {"item_id": item_id, "record_sha256": digest(record)}
    if record["status"] != "retrieved_historical_item":
        return {**base, "status": "unavailable_historical_record",
                "reference_status": record["status"]}
    entity = record["entity"]
    if (record.get("route") != "rest_history_then_exact_entitydata_revision"
            or entity.get("id") != item_id or entity.get("type") != "item"
            or digest(entity) != record.get("entity_json_sha256")
            or entity.get("lastrevid") != record.get("revid")
            or entity.get("modified") != record.get("timestamp")
            or record["timestamp"] > reference_time):
        raise ValueError("Historical name source provenance differs.")
    label = english_context_label(entity)
    if label is None:
        return {**base, "status": "missing_english_or_multilingual_default_label"}
    base.update(original_label=label["value"], language=label["language"],
                source_revid=record["revid"], source_timestamp=record["timestamp"])
    try:
        make_request(index, [label["value"]])
    except ValueError:
        return {**base, "status": "unsupported_query_surface"}
    return {**base, "status": "available", "surface": label["value"]}


def query_plan(candidate, records, policy):
    surfaces = {
        role: entity_surface(candidate[role + "_id"], records.get(candidate[role + "_id"]),
                             policy["reference_time"], policy["index"])
        for role in ("subject", "object")}
    requests = {
        role + "_phrase": make_request(policy["index"], [item["surface"]])
        for role, item in surfaces.items() if item["status"] == "available"}
    if all(item["status"] == "available" for item in surfaces.values()):
        terms = [surfaces[role]["surface"] for role in ("subject", "object")]
        options = {key: policy[key] for key in ("max_clause_freq", "max_diff_tokens")}
        requests["pair_proximity_count"] = make_request(policy["index"], terms, **options)
        requests["pair_passages"] = make_request(
            policy["index"], terms, retrieve=True, maxnum=policy["maxnum"],
            max_disp_len=policy["max_disp_len"], **options)
    return surfaces, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("references", "policy", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    selected = args.references / "selected-candidates.jsonl"
    checks = {selected: policy["selected_candidates_sha256"],
              args.references / "identity.json": policy["reference_identity_sha256"],
              Path(__file__): policy["processor_sha256"]}
    checks.update({Path(__file__).with_name(name): expected
                   for name, expected in policy["dependencies_sha256"].items()})
    if any(file_digest(path) != expected for path, expected in checks.items()):
        raise ValueError("Fixed sample, historical source or processor differs.")
    candidates = list(read_jsonl(selected))
    if (not candidates or len({r["candidate_id"] for r in candidates}) != len(candidates)
            or len(candidates) * 4 > policy["maximum_uncached_queries"]
            or policy["minimum_request_interval_seconds"] < 5):
        raise ValueError("Invalid candidate or request envelope.")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"policy_sha256": file_digest(args.policy),
                "selected_candidates_sha256": file_digest(selected)}
    with (args.output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_path = args.output / "identity.json"
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError("Previous attempt identity differs.")
        atomic_json(identity_path, identity)
        complete_path = args.output / "complete.json"
        if complete_path.exists():
            complete = read_json(complete_path)
            if complete["observations_sha256"] != file_digest(args.output / "observations.jsonl"):
                raise ValueError("Completed observations changed.")
            return
        client = CorpusCache(args.cache, budget=policy["request_budget"])
        started, last_query, rows = time.monotonic(), 0.0, {}
        state = {"status": "starting", "pid": os.getpid(), "completed": 0,
                 "total": len(candidates), "started_at": datetime.now(timezone.utc).isoformat()}

        def save():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(args.output / "state.json", state)

        try:
            while len(rows) < len(candidates):
                made_progress = False
                for candidate in candidates:
                    key = candidate["candidate_id"]
                    if key in rows:
                        continue
                    if time.monotonic() - started >= policy["maximum_wall_seconds"] - 100:
                        raise TimeoutError("Corpus retrieval reached its wall-time limit.")
                    path = args.references / "candidates" / (key.replace(":", "_") + ".json")
                    if not path.exists():
                        continue
                    reference = read_json(path)
                    if reference["candidate_id"] != key:
                        raise ValueError("Historical candidate identity differs.")
                    records = {}
                    for role in ("subject", "object"):
                        item_id = candidate[role + "_id"]
                        source = args.references / "entities" / (item_id + ".json")
                        if source.exists():
                            records[item_id] = read_json(source)
                    surfaces, requests = query_plan(candidate, records, policy)
                    plan = {"candidate_id": key, "surfaces": surfaces, "requests": requests,
                            "candidate_reference_sha256": digest(reference),
                            "identity": identity}
                    plan_path = args.output / "plans" / (key.replace(":", "_") + ".json")
                    if plan_path.exists() and read_json(plan_path) != plan:
                        raise ValueError("Previously frozen surface plan changed.")
                    atomic_json(plan_path, plan)
                    state.update(status="retrieving", candidate_id=key)
                    save()
                    queries = {}
                    for name, request in requests.items():
                        if time.monotonic() - started >= policy["maximum_wall_seconds"] - 100:
                            raise TimeoutError("Corpus retrieval reached its wall-time limit.")
                        time.sleep(max(0, policy["minimum_request_interval_seconds"]
                                       - (time.monotonic() - last_query)))
                        record, normalized = client.query(request, sample=0, retries=0)
                        last_query = time.monotonic()
                        queries[name] = {
                            **normalized, "request": request,
                            "request_number": record["request_number"],
                            "observed_at": record["observed_at"],
                            "response_sha256": record["response_sha256"]}
                    row = {
                        "candidate_id": key, "relation": candidate["relation"],
                        "subject_iri": "http://www.wikidata.org/entity/" + candidate["subject_id"],
                        "object_iri": "http://www.wikidata.org/entity/" + candidate["object_id"],
                        "surfaces": surfaces, "queries": queries,
                        "plan_sha256": file_digest(plan_path),
                        "status": "retrieval_diagnostic_no_semantic_label"}
                    output = args.output / "candidates" / (key.replace(":", "_") + ".json")
                    if output.exists() and read_json(output) != row:
                        raise ValueError("Previously retrieved observations changed.")
                    atomic_json(output, row)
                    rows[key] = row
                    state.update(completed=len(rows))
                    save()
                    made_progress = True
                if len(rows) < len(candidates) and not made_progress:
                    parent = read_json(args.references / "state.json")
                    if parent["status"] in {"complete", "stopped_before_completion"}:
                        state.update(status="waiting_for_missing_historical_records",
                                     pending=[r["candidate_id"] for r in candidates
                                              if r["candidate_id"] not in rows])
                        save()
                        return
                    state.update(status="waiting_for_historical_records")
                    save()
                    time.sleep(15)
            ordered = [rows[r["candidate_id"]] for r in candidates]
            write_jsonl(args.output / "observations.jsonl", ordered)
            atomic_json(complete_path, {
                **identity, "status": "retrieval_feasibility_complete_no_semantic_labels",
                "observations_sha256": file_digest(args.output / "observations.jsonl"),
                "by_relation": summarize(ordered), "interpretation": policy["interpretation"]})
            state.update(status="complete")
            save()
        except BaseException as error:
            state.update(status="stopped_with_error", error=f"{type(error).__name__}: {error}")
            save()
            raise


if __name__ == "__main__":
    main()
