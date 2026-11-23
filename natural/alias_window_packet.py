"""Verify frozen alias/window retrievals and prepare blinded passage judgments.

Annotation identities describe candidate/passage content. Retrieval conditions,
sampling weights, pointer identities and missing windows live in a separate map.
"""

from collections import Counter

from exposurelab.io import digest
from natural.cnf_corpus import (
    compare_windows, find_cnf_requests, normalize_cnf, normalize_pointer,
    pointer_request, sample_pointers, union_pointer_frames,
)
from natural.corpus import ENDPOINT
from natural.current_passage_packet import judge_item, review_item
from natural.passage_audit import RELATIONS


def checked_record(request, load_record):
    """Read an existing response through a caller-supplied, read-only loader."""
    record = load_record(request)
    if (record["endpoint"] != ENDPOINT or record["request"] != request
            or record["sample"] != 0 or record["http_status"] != 200
            or digest(record["response"]) != record["response_sha256"]):
        raise ValueError("Archived API response identity or checksum differs.")
    return record


def build_packet(sample, candidates, entities, observations, policy, *, load_record):
    """Cover the entire fixed sample, retaining zero-hit and unavailable cases."""
    sample_by_id = {row["candidate_id"]: row for row in sample}
    candidates_by_id = {row["candidate_id"]: row for row in candidates}
    if not sample or len(sample_by_id) != len(sample) or len(candidates_by_id) != len(candidates):
        raise ValueError("Candidate sample/frame identities must be nonempty and unique.")
    if not sample_by_id.keys() <= candidates_by_id.keys():
        raise ValueError("Sample includes a candidate outside its archived frame.")
    conditions = {
        f"{names}-distance-{distance}": (names, distance)
        for names in ("labels", "aliases") for distance in policy["proximity_tokens"]
    }
    expected = {(cid, condition) for cid in sample_by_id for condition in conditions}
    observed = [(row["candidate"]["candidate_id"], row["condition"]) for row in observations]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError("Retrievals do not cover the exact candidate/condition grid.")
    if len(policy["window_tokens"]) != 2 or policy["window_tokens"][0] >= policy["window_tokens"][1]:
        raise ValueError("Two ordered context-window sizes are required.")
    contexts, memberships, summaries = {}, [], []
    for row in observations:
        cid, condition = row["candidate"]["candidate_id"], row["condition"]
        selected, candidate = sample_by_id[cid], candidates_by_id[cid]
        prop = candidate["property_id"]
        if (prop not in RELATIONS or candidate["relation"] != RELATIONS[prop][0]
                or cid != f'{prop}:{candidate["subject_id"]}:{candidate["object_id"]}'):
            raise ValueError("Candidate triple or directed predicate is inconsistent.")
        if (row["candidate"] != selected or candidate["relation"] != selected["relation"]
                or candidate["subject_id"] != selected["subject"]["item_id"]
                or candidate["object_id"] != selected["object"]["item_id"]):
            raise ValueError("Sample, observation and current candidate identities differ.")
        if (not 0 < selected["inclusion_probability"] <= 1
                or selected["inclusion_probability"]
                != selected["relation_sample_size"] / selected["relation_population"]):
            raise ValueError("Candidate sampling probability differs from its stratum.")
        names, distance = conditions[condition]
        forms = [[selected[role]["primary_query"]] if names == "labels"
                 else selected[role]["queryable_forms"] for role in ("subject", "object")]
        requests = find_cnf_requests(
            policy["index"], *forms, max_diff_tokens=distance,
            max_clause_freq=policy["max_clause_freq"])
        sources = []
        for request in requests:
            raw = checked_record(request, load_record)
            sources.append({
                "request": request, "frame": normalize_cnf(raw["response"]),
                "response_sha256": raw["response_sha256"], "observed_at": raw["observed_at"],
            })
        if digest(sources) != digest(row["find_sources"]):
            raise ValueError("Stored query frames do not reproduce from archived responses.")
        frame = union_pointer_frames([source["frame"] for source in sources])
        if digest(frame) != digest(row["frame"]):
            raise ValueError("The alias-union pointer frame changed.")
        samples = sample_pointers(
            frame, policy["pointers_per_frame"], f'{policy["pointer_seed"]}:{cid}')
        if [pair["sample"] for pair in row["pairs"]] != samples:
            raise ValueError("Selected pointers or their inclusion probabilities changed.")
        availability = Counter()
        nested = full_documents = 0
        for pair in row["pairs"]:
            selection = pair["sample"]
            source = next(source for source in sources
                          if (selection["shard"], selection["pointer"]) in source["frame"]["pointers"])
            windows = []
            for width in policy["window_tokens"]:
                request = pointer_request(source["request"], source["frame"], selection, width)
                raw = checked_record(request, load_record)
                window = {
                    **normalize_pointer(request, raw["response"], source["frame"]),
                    "request": request, "response_sha256": raw["response_sha256"],
                    "observed_at": raw["observed_at"],
                }
                windows.append(window)
            if digest(windows) != digest(pair["windows"]):
                raise ValueError("Passage windows do not reproduce from archived responses.")
            comparison = compare_windows(*windows)
            if comparison != pair["comparison"]:
                raise ValueError("Window identity, dimensions or nesting assessment changed.")
            nested += comparison["nested"] is True
            pair_id = digest([cid, condition, selection["shard"], selection["pointer"]])
            for window in windows:
                availability[window["availability"]] += 1
                audit_id = None
                if window["availability"] == "retrieved":
                    human = review_item(candidate, entities, window)
                    model = judge_item(candidate, entities, window)
                    audit_id = model["audit_id"]
                    content = {"human": human, "model": model}
                    if audit_id in contexts and contexts[audit_id] != content:
                        raise ValueError("One annotation identity has conflicting content or entity revisions.")
                    contexts[audit_id] = content
                    full_documents += window["full_document"]
                memberships.append({
                    "candidate_id": cid, "relation": selected["relation"], "condition": condition,
                    "pair_id": pair_id, "shard": selection["shard"], "pointer": selection["pointer"],
                    "requested_window_tokens": window["requested_window_tokens"],
                    "audit_id": audit_id, "availability": window["availability"],
                    "text_sha256": window.get("text_sha256"), "doc_ix": window.get("doc_ix"),
                    "candidate_inclusion_probability": selected["inclusion_probability"],
                    "conditional_pointer_inclusion_probability": selection["conditional_inclusion_probability"],
                    "complete_frame_by_api": frame["complete_frame_by_api"],
                    "window_comparison": comparison,
                    "full_document": window.get("full_document"),
                })
        summaries.append({
            "candidate_id": cid, "relation": selected["relation"], "condition": condition,
            "candidate_inclusion_probability": selected["inclusion_probability"],
            "query_count": len(requests), "approx": frame["approx"],
            "complete_frame_by_api": frame["complete_frame_by_api"],
            "returned_pointer_count": frame["returned_pointer_count"],
            "exact_union_pointer_count": frame["exact_union_pointer_count"],
            "sampled_pointer_pairs": len(samples), "verified_nested_pairs": nested,
            "window_availability": dict(availability), "full_document_windows": full_documents,
        })
    order = sorted(contexts, key=lambda key: (digest([policy["pointer_seed"], "annotation-order", key]), key))
    return {
        "items": [contexts[key]["model"] for key in order],
        "human_items": [contexts[key]["human"] for key in order],
        "memberships": memberships, "conditions": summaries,
        "candidate_ids": sorted(sample_by_id),
        "interpretation": [
            "Every frozen candidate and condition remains represented, including zero-hit frames.",
            "Exact duplicate candidate/passage packets share one judgment; all memberships remain separate.",
            "Condition, count, pointer, nesting and sampling metadata are absent from annotation inputs.",
            "API-declared completeness is not independently established corpus recall.",
            "No semantic evidence label or accepted natural-fact cohort is produced here.",
        ],
    }
