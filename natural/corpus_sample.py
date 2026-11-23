"""Retrieve corpus evidence for the frozen DBpedia feasibility sample."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import time

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from natural.corpus import CorpusCache, make_request


def surface(entity):
    labels = sorted(entity["english_labels"])
    if not labels:
        return {"status": "missing_english_label"}
    label = labels[0]
    match = re.search(r" \(([^()]*)\)$", label)
    value = label[:match.start()] if match else label
    try:
        make_request("v4_olmo-mix-1124_llama", [value])
    except ValueError:
        return {"status": "unsupported_query_surface", "original_label": label}
    return {"status": "available", "original_label": label, "surface": value,
            "removed_title_qualifier": match.group(1) if match else None}


def query_plan(candidate, entities, policy):
    subject = surface(entities[candidate["canonical_subject_iri"]])
    obj = surface(entities[candidate["canonical_object_iri"]])
    requests = {}
    for name, endpoint in (("subject_phrase", subject), ("object_phrase", obj)):
        if endpoint["status"] == "available":
            requests[name] = make_request(policy["index"], [endpoint["surface"]])
    if subject["status"] == obj["status"] == "available":
        terms = [subject["surface"], obj["surface"]]
        options = {key: policy[key] for key in ("max_clause_freq", "max_diff_tokens")}
        requests["pair_proximity_count"] = make_request(policy["index"], terms, **options)
        requests["pair_passages"] = make_request(
            policy["index"], terms, retrieve=True, maxnum=policy["maxnum"],
            max_disp_len=policy["max_disp_len"], **options)
    return {"subject": subject, "object": obj}, requests


def summarize(rows):
    result = {}
    for relation in sorted({row["relation"] for row in rows}):
        group = [row for row in rows if row["relation"] == relation]
        docs = [doc for row in group
                for doc in row["queries"].get("pair_passages", {}).get("documents", [])]
        result[relation] = {
            "candidates": len(group),
            "completed_pair_queries": sum("pair_passages" in row["queries"] for row in group),
            "candidates_with_retrieved_passages": sum(
                any(d["availability"] == "retrieved"
                    for d in row["queries"].get("pair_passages", {}).get("documents", []))
                for row in group),
            "undetected_pairs": sum(
                row["queries"].get("pair_proximity_count", {}).get("evidence_status") == "undetected"
                for row in group),
            "approximate_pair_counts": sum(
                row["queries"].get("pair_proximity_count", {}).get("approx") is True
                for row in group),
            "passage_availability": dict(Counter(doc["availability"] for doc in docs)),
            "distinct_document_ids": len({doc["doc_ix"] for doc in docs if doc["doc_ix"] is not None}),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    metadata = read_json(args.metadata / "manifest.json")
    selected = args.references / "selected-candidates.jsonl"
    if file_digest(selected) != policy["selected_candidates_sha256"]:
        raise ValueError("The fixed sample changed.")
    if file_digest(args.metadata / "entities.jsonl") != metadata["entities_sha256"]:
        raise ValueError("Entity metadata changed.")
    reference_identity = read_json(args.references / "complete.json")
    if reference_identity["metadata_manifest_sha256"] != file_digest(args.metadata / "manifest.json"):
        raise ValueError("Sample and entity metadata have different provenance.")
    candidates = list(read_jsonl(selected))
    if len(candidates) * 4 > policy["maximum_uncached_queries"]:
        raise ValueError("Candidate sample exceeds the recorded request envelope.")
    entities = {row["iri"]: row for row in read_jsonl(args.metadata / "entities.jsonl")}
    identity = {
        "policy_sha256": file_digest(args.policy),
        "selected_candidates_sha256": file_digest(selected),
        "metadata_manifest_sha256": file_digest(args.metadata / "manifest.json"),
        "processor_sha256": file_digest(Path(__file__)),
        "client_sha256": file_digest(Path(__file__).with_name("corpus.py")),
    }
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output / "identity.json").exists() and read_json(args.output / "identity.json") != identity:
        raise ValueError("Existing retrieval has different inputs or source.")
    atomic_json(args.output / "identity.json", identity)
    if (args.output / "complete.json").exists():
        complete = read_json(args.output / "complete.json")
        if complete["observations_sha256"] != file_digest(args.output / "observations.jsonl"):
            raise ValueError("Completed observations changed.")
        print("Existing retrieval is complete and verified.")
        return
    client = CorpusCache(args.cache, budget=policy["request_budget"])
    rows, last_query = [], 0.0
    state = {"status": "retrieving", "pid": os.getpid(), "completed_candidates": 0,
             "total_candidates": len(candidates), "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_json(args.output / "state.json", state)
    try:
        for candidate in candidates:
            surfaces, plan = query_plan(candidate, entities, policy)
            queries = {}
            state["current_candidate"] = candidate["candidate_id"]
            for name, request in plan.items():
                time.sleep(max(0, policy["minimum_request_interval_seconds"] - (time.monotonic() - last_query)))
                record, normalized = client.query(
                    request, sample=policy["retrieval_sample"], retries=policy["retries"])
                last_query = time.monotonic()
                queries[name] = {
                    **normalized, "request": request, "request_number": record["request_number"],
                    "observed_at": record["observed_at"],
                    "response_sha256": record["response_sha256"],
                }
            rows.append({
                "candidate_id": candidate["candidate_id"], "relation": candidate["relation"],
                "subject_iri": candidate["canonical_subject_iri"],
                "object_iri": candidate["canonical_object_iri"],
                "surfaces": surfaces, "queries": queries,
                "status": "retrieval_diagnostic_no_semantic_label",
            })
            state.update(completed_candidates=len(rows), updated_at=datetime.now(timezone.utc).isoformat())
            atomic_json(args.output / "state.json", state)
        write_jsonl(args.output / "observations.jsonl", rows)
        atomic_json(args.output / "complete.json", {
            **identity, "status": "retrieval_feasibility_complete_no_semantic_labels",
            "observations_sha256": file_digest(args.output / "observations.jsonl"),
            "by_relation": summarize(rows), "interpretation": policy["interpretation"],
        })
        state.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
    except BaseException as error:
        state.update(status="stopped_with_error", error=f"{type(error).__name__}: {error}",
                     stopped_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
        raise
    print(f"Corpus feasibility retrieval completed for {len(rows)} candidates.")


if __name__ == "__main__":
    main()
