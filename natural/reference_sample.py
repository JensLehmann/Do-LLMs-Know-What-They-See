"""Retrieve a fixed, balanced historical-reference feasibility sample."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.wikipedia import (WikipediaCache, historical_request, normalize_historical,
                               normalize_revisions, revisions_request)


def select_candidates(candidates, per_relation, seed):
    groups = defaultdict(list)
    for row in candidates:
        groups[row["relation"]].append(row)
    return [row for _, group in sorted(groups.items())
            for row in sorted(group, key=lambda r: (
                digest([seed, r["candidate_id"]]), r["candidate_id"]))[:per_relation]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy, manifest = read_json(args.policy), read_json(args.metadata / "manifest.json")
    for key in ("candidates", "entities"):
        if file_digest(args.metadata / f"{key}.jsonl") != manifest[f"{key}_sha256"]:
            raise ValueError("DBpedia metadata identity differs.")
    candidates = select_candidates(
        read_jsonl(args.metadata / "candidates.jsonl"),
        policy["candidates_per_relation"], policy["selection_seed"])
    if Counter(row["relation"] for row in candidates) != {
            key: policy["candidates_per_relation"] for key in policy["relations"]}:
        raise ValueError("Sample relation coverage differs.")
    entities = {row["iri"]: row for row in read_jsonl(args.metadata / "entities.jsonl")}
    identity = {"policy_sha256": file_digest(args.policy),
                "metadata_manifest_sha256": file_digest(args.metadata / "manifest.json"),
                "processor_sha256": file_digest(Path(__file__)),
                "client_sha256": file_digest(Path(__file__).with_name("wikipedia.py"))}
    args.output.mkdir(parents=True, exist_ok=True)
    existing = args.output / "identity.json"
    if existing.exists() and read_json(existing) != identity:
        raise ValueError("Existing reference retrieval uses different inputs or code.")
    atomic_json(existing, identity)
    write_jsonl(args.output / "selected-candidates.jsonl", candidates)
    client = WikipediaCache(args.cache, budget=policy["request_budget"],
                            interval=policy["minimum_request_interval_seconds"],
                            prior_requests=policy["prior_preflight_requests"])
    ids = sorted({revid for row in candidates
                  for revid in entities[row["canonical_subject_iri"]]["source_wikipedia_revision_ids"]})
    source_revisions = {}
    for start in range(0, len(ids), 50):
        request = revisions_request(ids[start:start + 50])
        record = client.query(request)
        source_revisions.update(normalize_revisions(request, record["response"]))
    output_rows, statuses = [], Counter()
    for row in candidates:
        entity = entities[row["canonical_subject_iri"]]
        source_ids = entity["source_wikipedia_revision_ids"]
        evidence = [source_revisions[key] for key in source_ids]
        page_ids = {r["page_id"] for r in evidence if r["status"] == "located"}
        if not source_ids:
            result = {"status": "no_dbpedia_source_revision"}
        elif any(r["status"] != "located" for r in evidence):
            result = {"status": "source_revision_unavailable"}
        elif len(page_ids) != 1 or any(r["namespace"] != 0 for r in evidence):
            result = {"status": "ambiguous_or_nonarticle_source_page"}
        else:
            request = historical_request(next(iter(page_ids)), policy["reference_time"])
            record = client.query(request)
            result = normalize_historical(request, record["response"])
            result["cache_response_sha256"] = record["response_sha256"]
        complete = {**row, "source_revision_records": evidence, "reference": result,
                    "status": "reference_evidence_only_fact_validation_pending"}
        output_rows.append(complete)
        statuses[result["status"]] += 1
        atomic_json(args.output / "progress.json", {
            "status": "retrieving", "completed": len(output_rows), "total": len(candidates),
            "reference_statuses": dict(statuses), "updated_at": datetime.now(timezone.utc).isoformat()})
    write_jsonl(args.output / "references.jsonl", output_rows)
    atomic_json(args.output / "complete.json", {
        **identity, "status": "reference_retrieval_complete_not_fact_validation",
        "selected_candidates_sha256": file_digest(args.output / "selected-candidates.jsonl"),
        "references_sha256": file_digest(args.output / "references.jsonl"),
        "reference_statuses": dict(statuses), "candidates": len(output_rows),
        "interpretation": [
            "No model outcomes enter selection or retrieval.",
            "Article content must still be checked for relation semantics and all valid answers.",
            "Missing source metadata or unavailable history is not proof a candidate is false.",
        ],
    })
    print(f"Retrieved reference evidence for {len(output_rows)} candidates: {dict(statuses)}")


if __name__ == "__main__":
    main()
