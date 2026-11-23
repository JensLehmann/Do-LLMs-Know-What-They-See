"""Prepare literal corpus queries from an archived Wikidata endpoint frame."""

import argparse
from collections import Counter
from pathlib import Path

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.corpus import make_request
from natural.wikidata_history import english_context_label
from natural.wikidata_query import attach_statements, normalize_entities

VERSION = "wikidata-endpoint-query-plan-v1"


def load_frame(folder, source_candidates, expected_manifest_sha256):
    complete = folder / "complete.json"
    if file_digest(complete) != expected_manifest_sha256:
        raise ValueError("Endpoint frame completion identity differs.")
    manifest = read_json(complete)
    if (manifest["status"] != "current_entity_frame_complete_validation_pending"
            or manifest["policy_sha256"] != file_digest(folder / "policy.json")
            or manifest["source_candidates_sha256"] != file_digest(source_candidates)
            or manifest["candidates_sha256"] != file_digest(folder / "candidates.jsonl")
            or manifest["entities_sha256"] != file_digest(folder / "entities.jsonl")):
        raise ValueError("Frame, source pool or entity inventory differs.")
    originals = list(read_jsonl(source_candidates))
    candidates = list(read_jsonl(folder / "candidates.jsonl"))
    records = list(read_jsonl(folder / "entities.jsonl"))
    entities = {row["item_id"]: row for row in records}
    wanted = {row[role + "_id"] for row in originals for role in ("subject", "object")}
    if (len({row["candidate_id"] for row in originals}) != len(originals)
            or len(records) != len(entities) or set(entities) != wanted
            or len(originals) != manifest["candidates"] or len(records) != manifest["entities"]):
        raise ValueError("Candidate or entity identities are missing or repeated.")
    for item_id, record in entities.items():
        normalized = normalize_entities({"entities": {item_id: record["entity"]}}, [item_id])[item_id]
        if {key: value for key, value in record.items() if key != "acquisition"} != normalized:
            raise ValueError("Entity content, revision or checksum differs.")
    if candidates != [attach_statements(row, entities) for row in originals]:
        raise ValueError("Candidate statement/rank reconciliation differs.")
    return candidates, entities, manifest


def entity_surface(item_id, entities, index):
    record = entities[item_id]
    if record["item_id"] != item_id or digest(record["entity"]) != record["entity_json_sha256"]:
        raise ValueError("Entity identity or payload differs.")
    result = {"item_id": item_id, "record_sha256": digest(record)}
    if record["status"] == "missing_from_entity_api":
        return {**result, "status": "identity_missing_from_entity_api"}
    if record["status"] != "retrieved_current_wikidata_entity":
        raise ValueError("Unexpected entity acquisition status.")
    label = english_context_label(record["entity"])
    if label is None:
        return {**result, "status": "missing_english_or_multilingual_default_label"}
    result.update(original_label=label["value"], language=label["language"],
                  source_revid=record["revision"], source_timestamp=record["modified"])
    try:
        make_request(index, [label["value"]])
    except ValueError:
        return {**result, "status": "unsupported_query_surface"}
    return {**result, "status": "available", "surface": label["value"]}


def query_plan(candidate, entities, policy):
    if candidate["candidate_id"] != ":".join(
            candidate[key] for key in ("property_id", "subject_id", "object_id")):
        raise ValueError("Candidate ID and endpoints disagree.")
    surfaces = {role: entity_surface(candidate[role + "_id"], entities, policy["index"])
                for role in ("subject", "object")}
    requests = {role + "_phrase": make_request(policy["index"], [row["surface"]])
                for role, row in surfaces.items() if row["status"] == "available"}
    if all(row["status"] == "available" for row in surfaces.values()):
        terms = [surfaces[role]["surface"] for role in ("subject", "object")]
        options = {key: policy[key] for key in ("max_clause_freq", "max_diff_tokens")}
        requests["pair_proximity_count"] = make_request(policy["index"], terms, **options)
        requests["pair_passages"] = make_request(
            policy["index"], terms, retrieve=True, maxnum=policy["maxnum"],
            max_disp_len=policy["max_disp_len"], **options)
    return {
        "version": VERSION, "candidate_id": candidate["candidate_id"],
        "relation": candidate["relation"], "subject_id": candidate["subject_id"],
        "property_id": candidate["property_id"], "object_id": candidate["object_id"],
        "candidate_sha256": digest(candidate), "statement_status": candidate["statement_status"],
        "surfaces": surfaces, "requests": requests, "status": "queries_prepared_not_executed",
    }


def prepare(frame, source_candidates, policy_path, output):
    policy = read_json(policy_path)
    candidates, entities, manifest = load_frame(
        frame, source_candidates, policy["frame_manifest_sha256"])
    if file_digest(Path(__file__)) != policy["processor_sha256"]:
        raise ValueError("Query planner differs from the frozen policy.")
    selected = policy["selected_candidate_ids"]
    available = {row["candidate_id"]: row for row in candidates}
    if not selected or len(set(selected)) != len(selected) or set(selected) - available.keys():
        raise ValueError("Selection must explicitly identify unique candidates in this frame.")
    if output.exists():
        raise ValueError("Use a fresh query-plan directory.")
    plans = [query_plan(available[cid], entities, policy) for cid in selected]
    requests = {digest(request): request for plan in plans for request in plan["requests"].values()}
    if len(requests) > policy["maximum_distinct_requests"]:
        raise ValueError("Query plan exceeds the prospective request bound.")
    write_jsonl(output / "plans.jsonl", plans)
    write_jsonl(output / "requests.jsonl", [{"request_sha256": key, "request": value}
                                         for key, value in sorted(requests.items())])
    atomic_json(output / "complete.json", {
        "status": "queries_prepared_not_executed", "version": VERSION,
        "policy_sha256": file_digest(policy_path),
        "frame_manifest_sha256": policy["frame_manifest_sha256"],
        "source_candidates_sha256": manifest["source_candidates_sha256"],
        "candidates": len(plans), "distinct_requests": len(requests),
        "surface_statuses": dict(Counter(record["status"] for plan in plans
                                        for record in plan["surfaces"].values())),
        "plans_sha256": file_digest(output / "plans.jsonl"),
        "requests_sha256": file_digest(output / "requests.jsonl"),
        "meaning": "Literal queries, not verified mentions, accepted claims or measured exposure. "
                   "Missing labels and revision discrepancies remain explicit.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "source-candidates", "policy", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.frame, args.source_candidates, args.policy, args.output)


if __name__ == "__main__":
    main()
