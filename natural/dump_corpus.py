"""Prepare corpus queries from a verified official-Wikidata candidate frame.

This step makes no network requests and assigns no truth or exposure labels.
It uses literal labels from the same dump, with no old-dataset alias fallback.
"""

import argparse
from collections import Counter
from pathlib import Path

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.corpus import INDEXES, make_request
from natural.wikidata_dump import ITEM, PROPERTY, statement_object

VERSION = "official-wikidata-query-plan-v1"


def load_frame(folder, *, expected_manifest_sha256):
    """Validate the completed frame and its identity/statement joins."""
    manifest_path = folder / "complete.json"
    if file_digest(manifest_path) != expected_manifest_sha256:
        raise ValueError("Frame completion manifest differs from the pinned identity.")
    manifest = read_json(manifest_path)
    if (manifest["status"] != "verified_dump_candidate_frame_validation_pending"
            or manifest["archive_sha1"] != manifest["source"]["publisher_sha1"]
            or manifest["compressed_bytes"] != manifest["source"]["bytes"]
            or manifest["policy_sha256"] != file_digest(folder / "policy.json")):
        raise ValueError("The frame does not have verified complete-source provenance.")
    policy = read_json(folder / "policy.json")
    if manifest["source"] != policy["source"]:
        raise ValueError("Frame and extraction policy name different dump sources.")
    for name in ("candidates", "entities"):
        if file_digest(folder / f"{name}.jsonl") != manifest[f"{name}_sha256"]:
            raise ValueError(f"Frame {name} file differs from its completion manifest.")
    candidates = list(read_jsonl(folder / "candidates.jsonl"))
    entities = {}
    for entity in read_jsonl(folder / "entities.jsonl"):
        item = entity["item_id"]
        if not ITEM.fullmatch(item) or item in entities:
            raise ValueError("Repeated or invalid identity record.")
        if entity["status"] not in {"same_dump_identity_metadata", "absent_from_source_dump"}:
            raise ValueError("Unexpected entity identity status.")
        entities[item] = entity
    seen, subjects, counts = set(), set(), Counter()
    for row in candidates:
        cid, prop = row["candidate_id"], row["property_id"]
        subject, obj = row["subject_id"], row["object_id"]
        if (not PROPERTY.fullmatch(prop) or not ITEM.fullmatch(subject)
                or not ITEM.fullmatch(obj) or cid != f"{prop}:{subject}:{obj}"
                or cid in seen or (prop, subject) in subjects
                or policy["properties"].get(prop) != row["relation"]):
            raise ValueError("Candidate identifiers or relation mapping are inconsistent.")
        seen.add(cid)
        subjects.add((prop, subject))
        counts[prop] += 1
        identity = entities.get(subject)
        if (identity is None or identity["status"] != "same_dump_identity_metadata"
                or {k: v for k, v in identity.items() if k != "status"} != row["subject_identity"]):
            raise ValueError("Candidate subject and identity inventory disagree.")
        objects = [(statement_object(s, prop), s["rank"]) for s in row["statements"]]
        all_objects = sorted({item for item, _ in objects if item is not None})
        selectable = sorted({item for item, rank in objects
                             if item is not None and rank != "deprecated"})
        if (row["source_objects"] != all_objects or row["selection_objects"] != selectable
                or obj not in selectable or any(item not in entities for item in all_objects)):
            raise ValueError("Candidate object/statement inventory is inconsistent.")
    if dict(counts) != {p: n for p, n in manifest["sampling"]["sampled_subjects"].items() if n}:
        raise ValueError("Candidate counts differ from the completed sampling record.")
    wanted = {item for row in candidates for item in (row["subject_id"], *row["source_objects"])}
    if set(entities) != wanted:
        raise ValueError("Identity inventory does not match the frame's requested items.")
    return candidates, entities, manifest


def entity_surface(item_id, entities, index):
    if index not in INDEXES:
        raise ValueError("Use a verified corpus index.")
    record = entities.get(item_id)
    if record is None:
        raise ValueError("The frame lacks an explicit identity/missingness record.")
    if record["item_id"] != item_id:
        raise ValueError("Identity metadata belongs to a different item.")
    result = {"item_id": item_id, "record_sha256": digest(record)}
    if record["status"] == "absent_from_source_dump":
        return {**result, "status": "identity_absent_from_source_dump"}
    if record["item_id"] != item_id or record["status"] != "same_dump_identity_metadata":
        raise ValueError("Unexpected identity metadata.")
    labels = record.get("labels", {})
    chosen = next(((language, labels[language]) for language in ("en", "mul")
                   if language in labels and labels[language].get("value", "").strip()), None)
    if chosen is None:
        return {**result, "status": "missing_english_or_multilingual_default_label"}
    language, label = chosen
    if label["language"] != language:
        raise ValueError("Label language differs from its metadata field.")
    result.update(original_label=label["value"], language=label["language"],
                  source_line_sha256=record["line_sha256"],
                  source_revid=record.get("lastrevid"), source_timestamp=record.get("modified"))
    try:
        make_request(index, [label["value"]])
    except ValueError:
        return {**result, "status": "unsupported_query_surface"}
    return {**result, "status": "available", "surface": label["value"]}


def query_plan(candidate, entities, policy):
    expected = f"{candidate['property_id']}:{candidate['subject_id']}:{candidate['object_id']}"
    if candidate["candidate_id"] != expected:
        raise ValueError("Candidate ID and query endpoints disagree.")
    surfaces = {role: entity_surface(candidate[role + "_id"], entities, policy["index"])
                for role in ("subject", "object")}
    requests = {role + "_phrase": make_request(policy["index"], [record["surface"]])
                for role, record in surfaces.items() if record["status"] == "available"}
    if all(record["status"] == "available" for record in surfaces.values()):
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
        "candidate_sha256": digest(candidate), "surfaces": surfaces, "requests": requests,
        "status": "queries_prepared_not_executed",
    }


def prepare(frame, policy_path, output):
    policy = read_json(policy_path)
    candidates, entities, manifest = load_frame(
        frame, expected_manifest_sha256=policy["frame_manifest_sha256"])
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
        raise ValueError("The prepared query count exceeds its prospective request envelope.")
    write_jsonl(output / "plans.jsonl", plans)
    write_jsonl(output / "requests.jsonl", [{"request_sha256": key, "request": value}
                                         for key, value in sorted(requests.items())])
    atomic_json(output / "complete.json", {
        "status": "queries_prepared_not_executed", "version": VERSION,
        "policy_sha256": file_digest(policy_path),
        "frame_manifest_sha256": policy["frame_manifest_sha256"],
        "archive_sha256": manifest["archive_sha256"],
        "source": manifest["source"], "candidates": len(plans),
        "query_assignments": sum(len(plan["requests"]) for plan in plans),
        "distinct_requests": len(requests),
        "surface_statuses": dict(Counter(record["status"] for plan in plans
                                        for record in plan["surfaces"].values())),
        "plans_sha256": file_digest(output / "plans.jsonl"),
        "requests_sha256": file_digest(output / "requests.jsonl"),
        "interpretation": (
            "Literal labels identify query strings, not verified mentions. Missing names "
            "remain missing. No truth, corpus evidence, exposure count or model outcome "
            "was inferred. These queries do not establish final study eligibility."
        ),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "policy", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.frame, args.policy, args.output)


if __name__ == "__main__":
    main()
