"""Retrieve historical Wikipedia context for fixed Wikidata candidates.

This source expansion does not accept facts, equate redirects, or provide a
blinded extraction audit. Every reference remains available for semantic review.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl
from natural.wikipedia import (
    WikipediaCache, historical_request, normalize_historical, normalize_redirect_title,
    normalize_title, redirect_title_request, title_request,
)


def plan_reference(candidate, record):
    if record.get("item_id") != candidate["subject_id"]:
        raise ValueError("Subject context belongs to a different item.")
    base = {"candidate_id": candidate["candidate_id"], "subject_id": candidate["subject_id"],
            "reference_time": record["reference_time"],
            "subject_record_sha256": digest(record)}
    if record["status"] != "retrieved_historical_item":
        return {**base, "status": "subject_reference_unresolved"}
    entity = record["entity"]
    if (record.get("route") != "rest_history_then_exact_entitydata_revision"
            or entity.get("id") != candidate["subject_id"] or entity.get("type") != "item"
            or digest(entity) != record.get("entity_json_sha256")
            or entity.get("lastrevid") != record.get("revid")
            or entity.get("modified") != record.get("timestamp")
            or record["timestamp"] > record["reference_time"]):
        raise ValueError("Historical entity provenance differs.")
    sitelink = entity.get("sitelinks", {}).get("enwiki")
    if sitelink is None:
        return {**base, "status": "no_historical_english_sitelink"}
    if sitelink.get("site") != "enwiki":
        raise ValueError("Unexpected sitelink site.")
    request = title_request(sitelink["title"])
    return {**base, "status": "title_discovery_required",
            "historical_sitelink": sitelink, "title_request": request,
            "subject_revid": record["revid"], "subject_timestamp": record["timestamp"]}


def retrieve_context(candidate, subject, client):
    plan = plan_reference(candidate, subject)
    if plan["status"] != "title_discovery_required":
        return plan
    source = client.query(plan["title_request"])
    mapping = normalize_title(plan["title_request"], source["response"])
    result = {**plan, "title_mapping": mapping,
              "title_response_sha256": source["response_sha256"]}
    if mapping["status"] != "current_page_id_located":
        return {**result, "status": "current_title_mapping_unresolved"}
    request = historical_request(mapping["page_id"], plan["reference_time"])
    source = client.query(request)
    historical = normalize_historical(request, source["response"])
    return {**result, "status": "reference_context_retrieved_requires_semantic_review"
            if historical["status"] == "retrieved_historical_wikitext" and not historical["redirect"]
            else "historical_article_context_requires_followup",
            "historical_request": request, "reference": historical,
            "historical_response_sha256": source["response_sha256"],
            "interpretation": "Check identity, title reuse, redirect scope, relation and dates. "
            "Wikipedia may share provenance with the KG; this is not independent corroboration."}


def retrieve_redirect_followup(prior, client):
    """Add source context through an explicit current redirect after a failed lookup.

    The original unresolved lookup remains intact. This returns additional
    evidence, never a replacement subject identity or an accepted fact.
    """
    historical = prior.get("reference", {})
    if (prior.get("status") != "historical_article_context_requires_followup"
            or not (historical.get("status") == "no_revision_at_reference_time"
                    or historical.get("redirect") is True)):
        raise ValueError("Redirect follow-up requires an unresolved historical article lookup.")
    request = redirect_title_request(prior["historical_sitelink"]["title"])
    source = client.query(request)
    mapping = normalize_redirect_title(request, source["response"])
    result = {
        "candidate_id": prior["candidate_id"], "subject_id": prior["subject_id"],
        "reference_time": prior["reference_time"], "original_context_sha256": digest(prior),
        "title_request": request, "title_response_sha256": source["response_sha256"],
        "navigation": mapping,
        "interpretation": "Additional context through current navigation. This does not "
        "establish that the redirect existed at the reference time or prove entity equivalence. "
        "Validate identity and scope from historical content; preserve the original failed lookup.",
    }
    if not mapping.get("redirect_chain") or mapping["status"] != "current_page_id_located":
        return {**result, "status": "no_additional_redirect_context"}
    request = historical_request(mapping["page_id"], prior["reference_time"])
    source = client.query(request)
    reference = normalize_historical(request, source["response"])
    return {**result, "reference": reference, "historical_request": request,
            "historical_response_sha256": source["response_sha256"],
            "status": "additional_historical_context_requires_semantic_review"
            if reference["status"] == "retrieved_historical_wikitext" and not reference["redirect"]
            else "redirect_context_unresolved"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("references", "policy", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    candidates_file = args.references / "selected-candidates.jsonl"
    if (file_digest(candidates_file) != policy["candidates_sha256"]
            or file_digest(Path(__file__)) != policy["processor_sha256"]
            or file_digest(Path(__file__).with_name("wikipedia.py")) != policy["client_sha256"]):
        raise ValueError("Frozen source or candidate identity differs.")
    candidates = {r["candidate_id"]: r for r in read_jsonl(candidates_file)}
    selected = policy["selected_candidate_ids"]
    if (len(set(selected)) != len(selected) or not selected or not set(selected) <= set(candidates)
            or len(selected) > policy["maximum_candidates"]):
        raise ValueError("Invalid fixed context sample.")
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"policy_sha256": file_digest(args.policy),
                "reference_identity_sha256": file_digest(args.references / "identity.json")}
    with (args.output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "identity.json"
        if path.exists() and read_json(path) != identity:
            raise ValueError("Previous context attempt has different inputs.")
        atomic_json(path, identity)
        client = WikipediaCache(args.cache, budget=policy["shared_request_budget"],
                                interval=policy["minimum_request_interval_seconds"])
        started, completed = time.monotonic(), {}
        state = {"status": "starting", "pid": os.getpid(), "completed": 0, "total": len(selected),
                 "started_at": datetime.now(timezone.utc).isoformat()}

        def save():
            state["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(args.output / "state.json", state)

        try:
            while len(completed) < len(selected):
                made_progress = False
                for key in selected:
                    if key in completed:
                        continue
                    if time.monotonic() - started >= policy["maximum_wall_seconds"] - 120:
                        raise TimeoutError("Context retrieval reached its wall-time limit.")
                    candidate = candidates[key]
                    subject_path = args.references / "entities" / (candidate["subject_id"] + ".json")
                    if not subject_path.exists():
                        continue
                    state.update(status="retrieving", candidate_id=key)
                    save()
                    subject = read_json(subject_path)
                    if subject["reference_time"] != policy["reference_time"]:
                        raise ValueError("Subject reference time differs.")
                    # Recompute derived context against validated cache entries
                    # when resuming; do not trust an unverified output file.
                    row = retrieve_context(candidate, subject, client)
                    output = args.output / (key.replace(":", "_") + ".json")
                    if output.exists() and read_json(output) != row:
                        raise ValueError("Previously retrieved context changed.")
                    atomic_json(output, row)
                    completed[key] = file_digest(output)
                    state.update(completed=len(completed))
                    save()
                    made_progress = True
                if len(completed) < len(selected) and not made_progress:
                    parent = read_json(args.references / "state.json")
                    if parent["status"] in {"stopped_before_completion", "complete"}:
                        state.update(status="waiting_for_missing_subject_references",
                                     pending=[key for key in selected if key not in completed])
                        save()
                        return
                    state.update(status="waiting_for_subject_references")
                    save()
                    time.sleep(15)
            atomic_json(args.output / "complete.json", {
                "status": "context_expansion_complete_semantic_validation_pending",
                "identity": identity, "context_sha256": completed})
            state.update(status="complete")
            save()
        except BaseException as error:
            state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}")
            save()
            raise


if __name__ == "__main__":
    main()
