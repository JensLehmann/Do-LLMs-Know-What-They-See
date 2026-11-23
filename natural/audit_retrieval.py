"""Select a development-disjoint audit frame and retrieve its corpus passages."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.corpus import CorpusCache
from natural.corpus_sample import query_plan, summarize, surface
from natural.panel_audit import name_key


def component_map(candidates, entities):
    """Connect every source answer and ambiguous in-frame alias before splitting."""
    parents = {}
    def root(key):
        parents.setdefault(key, key)
        if parents[key] != key:
            parents[key] = root(parents[key])
        return parents[key]
    def union(left, right):
        a, b = root(left), root(right)
        if a != b:
            parents[max(a, b)] = min(a, b)
    used = set()
    for row in candidates:
        subject = row["canonical_subject_iri"]
        objects = set(row["canonical_source_objects"]) | {row["canonical_object_iri"]}
        used.add(subject)
        used.update(objects)
        for obj in objects:
            union(subject, obj)
    by_name = {}
    for iri in sorted(used):
        entity = entities[iri]
        labels = set(entity["english_labels"] + entity["english_alias_labels"])
        query_surface = surface(entity)
        if query_surface["status"] == "available":
            labels.add(query_surface["surface"])
        for label in sorted(labels):
            key = name_key(label)
            if key:
                if key in by_name:
                    union(iri, by_name[key])
                else:
                    by_name[key] = iri
    return {row["candidate_id"]: root(row["canonical_subject_iri"]) for row in candidates}


def select(candidates, entities, development_ids, per_relation, seed, relations):
    if len({row["candidate_id"] for row in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate IDs.")
    mapping = component_map(candidates, entities)
    if not development_ids <= set(mapping):
        raise ValueError("Development candidates are absent from the pinned frame.")
    excluded_components = {mapping[cid] for cid in development_ids}
    groups, excluded = defaultdict(list), []
    for row in candidates:
        if mapping[row["candidate_id"]] in excluded_components:
            excluded.append(row["candidate_id"])
        else:
            groups[row["relation"]].append(row)
    if set(groups) != set(relations) or any(len(groups[key]) < per_relation for key in relations):
        raise ValueError("Insufficient independent candidates; do not relax exclusions silently.")
    selected = [
        row for relation in sorted(relations)
        for row in sorted(groups[relation], key=lambda r: (digest([seed, r["candidate_id"]]),
                                                          r["candidate_id"]))[:per_relation]
    ]
    return selected, {
        "excluded_development_candidates": len(development_ids),
        "excluded_connected_candidates": len(excluded),
        "excluded_candidate_ids": sorted(excluded),
        "eligible_by_relation": {key: len(groups[key]) for key in sorted(groups)},
        "component_id_by_selected_candidate": {r["candidate_id"]: mapping[r["candidate_id"]]
                                               for r in selected},
        "component_rule": "All canonical source answers, shared subjects, normalized labels/aliases "
                          "and the stripped literal query surface within the frozen frame",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("select", "retrieve"):
        child = sub.add_parser(command)
        child.add_argument("--metadata", type=Path, required=True)
        child.add_argument("--policy", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        if command == "select":
            child.add_argument("--development", type=Path, required=True)
        else:
            child.add_argument("--frame", type=Path, required=True)
            child.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    policy, manifest = read_json(args.policy), read_json(args.metadata / "manifest.json")
    if file_digest(args.metadata / "manifest.json") != policy["metadata_manifest_sha256"]:
        raise ValueError("Pinned metadata manifest changed.")
    for key in ("candidates", "entities"):
        if file_digest(args.metadata / f"{key}.jsonl") != manifest[f"{key}_sha256"]:
            raise ValueError("Pinned metadata content changed.")
    entities = {row["iri"]: row for row in read_jsonl(args.metadata / "entities.jsonl")}
    if args.action == "select":
        if args.output.exists():
            raise SystemExit("Use a fresh audit frame.")
        if file_digest(args.development) != policy["development_candidates_sha256"]:
            raise ValueError("Recorded development sample changed.")
        candidates = list(read_jsonl(args.metadata / "candidates.jsonl"))
        development_ids = {row["candidate_id"] for row in read_jsonl(args.development)}
        selected, exclusions = select(
            candidates, entities, development_ids, policy["candidates_per_relation"],
            policy["selection_seed"], policy["relations"])
        write_jsonl(args.output / "selected-candidates.jsonl", selected)
        atomic_json(args.output / "exclusions.json", exclusions)
        atomic_json(args.output / "manifest.json", {
            "status": "independent_audit_frame_selected_no_queries_or_labels",
            "policy_sha256": file_digest(args.policy),
            "metadata_manifest_sha256": file_digest(args.metadata / "manifest.json"),
            "processor_sha256": file_digest(Path(__file__)),
            "selected_candidates_sha256": file_digest(args.output / "selected-candidates.jsonl"),
            "exclusions_sha256": file_digest(args.output / "exclusions.json"),
            "candidates": len(selected),
            "interpretation": "This is an extraction-audit frame, not the final natural-fact panel. "
                              "No reference validity, corpus result or model outcome enters selection.",
        })
        print(f"Selected {len(selected)} candidates; excluded {len(exclusions['excluded_candidate_ids'])} "
              "connected development candidates.")
        return
    frame = read_json(args.frame / "manifest.json")
    selected = args.frame / "selected-candidates.jsonl"
    if (frame["status"] != "independent_audit_frame_selected_no_queries_or_labels"
            or frame["policy_sha256"] != file_digest(args.policy)
            or frame["selected_candidates_sha256"] != file_digest(selected)):
        raise ValueError("Audit frame differs from the recorded policy.")
    candidates = list(read_jsonl(selected))
    if len(candidates) * 4 > policy["maximum_pair_queries"]:
        raise ValueError("Request plan exceeds the audit envelope.")
    identity = {
        "policy_sha256": file_digest(args.policy),
        "frame_manifest_sha256": file_digest(args.frame / "manifest.json"),
        "selected_candidates_sha256": file_digest(selected),
        "metadata_manifest_sha256": file_digest(args.metadata / "manifest.json"),
        "processor_sha256": file_digest(Path(__file__)),
        "dependencies_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("corpus.py", "corpus_sample.py", "panel_audit.py")
        },
    }
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output / "identity.json").exists() and read_json(args.output / "identity.json") != identity:
        raise ValueError("Existing retrieval has different provenance.")
    atomic_json(args.output / "identity.json", identity)
    if (args.output / "complete.json").exists():
        if read_json(args.output / "complete.json")["observations_sha256"] != file_digest(
                args.output / "observations.jsonl"):
            raise ValueError("Completed audit retrieval changed.")
        print("Existing audit retrieval is complete and verified.")
        return
    client = CorpusCache(args.cache, budget=policy["request_budget"])
    state = {"status": "retrieving", "pid": os.getpid(), "completed_candidates": 0,
             "total_candidates": len(candidates), "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_json(args.output / "state.json", state)
    rows, last_query = [], 0.
    try:
        for candidate in candidates:
            surfaces, plan = query_plan(candidate, entities, policy)
            queries = {}
            state["current_candidate"] = candidate["candidate_id"]
            for name, request in plan.items():
                time.sleep(max(0, policy["minimum_request_interval_seconds"] -
                               (time.monotonic() - last_query)))
                record, normalized = client.query(request, sample=0, retries=0)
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
                "status": "independent_audit_retrieval_no_semantic_label",
            })
            state.update(completed_candidates=len(rows), updated_at=datetime.now(timezone.utc).isoformat())
            atomic_json(args.output / "state.json", state)
        write_jsonl(args.output / "observations.jsonl", rows)
        atomic_json(args.output / "complete.json", {
            **identity, "status": "retrieval_feasibility_complete_no_semantic_labels",
            "purpose": "Independent extraction audit",
            "observations_sha256": file_digest(args.output / "observations.jsonl"),
            "by_relation": summarize(rows),
        })
        state.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
    except BaseException as error:
        state.update(status="stopped_with_error", error=f"{type(error).__name__}: {error}",
                     stopped_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
        raise
    print(f"Completed corpus retrieval for {len(rows)} independent audit candidates.")


if __name__ == "__main__":
    main()
