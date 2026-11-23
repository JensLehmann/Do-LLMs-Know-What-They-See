"""Inventory current Wikidata metadata and conservative development overlap.

These checks establish source consistency and missingness, not claim truth or
eligibility. Historical names enter blocking only, never current entity cards.
"""

from collections import defaultdict

from exposurelab.io import digest
from natural.leakage_blocks import build_blocks
from natural.wikidata_dump import ITEM, statement_object
from natural.wikidata_query import ENTITY, attach_statements, normalize_entities


def english_names(entity):
    """Names relevant to English prompts, with multilingual-default fallback."""
    names = []
    for language, label in entity.get("labels", {}).items():
        if language in {"en", "mul"} or language.startswith("en-"):
            names.append(label["value"])
    for language, values in entity.get("aliases", {}).items():
        if language in {"en", "mul"} or language.startswith("en-"):
            names.extend(value["value"] for value in values)
    if any(not isinstance(name, str) for name in names):
        raise ValueError("Entity names must be strings.")
    return sorted({name for name in names if name.strip()})


def current_inventory(candidates, entity_records):
    """Keep every relation value for blocking, including deprecated values."""
    entities, aliases = {}, {}
    for record in entity_records:
        item = record["item_id"]
        if item in entities or not ITEM.fullmatch(item):
            raise ValueError("Repeated or invalid current entity ID.")
        expected = normalize_entities({"entities": {item: record["entity"]}}, [item])[item]
        if {key: value for key, value in record.items() if key != "acquisition"} != expected:
            raise ValueError("Current entity metadata or revision does not reproduce.")
        entities[item] = record
        if record["status"] == "retrieved_current_wikidata_entity":
            aliases[ENTITY + item] = english_names(record["entity"])

    rows, records, seen, needed_by = [], [], set(), defaultdict(set)
    for candidate in candidates:
        cid = candidate["candidate_id"]
        subject, obj, prop = (candidate[key] for key in ("subject_id", "object_id", "property_id"))
        if cid in seen or cid != f"{prop}:{subject}:{obj}":
            raise ValueError("Repeated or inconsistent candidate ID.")
        seen.add(cid)
        if subject not in entities or obj not in entities:
            raise ValueError("A sampled endpoint lacks an explicit metadata/missingness record.")
        current = attach_statements(candidate, entities)
        identifiers = {subject, obj}
        alternatives, qualifiers = [], set()
        for statement in current.get("statements", []):
            value = statement_object(statement, prop)
            if value is not None:
                identifiers.add(value)
                alternatives.append({"item_id": value, "rank": statement["rank"],
                                     "statement_id": statement["id"]})
            qualifiers.update(statement.get("qualifiers", {}))
        unavailable = []
        for item in identifiers:
            if item not in entities:
                needed_by[item].add(cid)
                unavailable.append(item)
            elif entities[item]["status"] != "retrieved_current_wikidata_entity":
                unavailable.append(item)
        rows.append({"candidate_id": cid, "entity_ids": sorted(ENTITY + item for item in identifiers)})
        records.append({
            "candidate_id": cid, "statement_status": current["statement_status"],
            "alternative_values_all_ranks": alternatives,
            "qualifier_properties": sorted(qualifiers),
            "current_metadata_unavailable": sorted(unavailable),
            "current_english_names_missing": sorted(
                item for item in identifiers if not aliases.get(ENTITY + item)),
            "subject_record_sha256": digest(entities[subject]),
            "object_record_sha256": digest(entities[obj]),
        })
    return {
        "rows": rows, "aliases": aliases, "candidate_metadata": records,
        "additional_entity_requests": [
            {"item_id": item, "needed_by": sorted(cids)}
            for item, cids in sorted(needed_by.items())],
        "interpretation": "Current statements and English/default names only. All-rank values "
        "are blocking constraints, not accepted answers; qualifiers require separate scope judgment.",
    }


def development_overlap(current, development):
    """Union known names/IDs across versions without merging entity identities."""
    if development["status"] != "development_inventory_for_blocking_only":
        raise ValueError("Use an explicit development inventory.")
    primary_ids = {row["candidate_id"] for row in current["rows"]}
    if len(primary_ids) != len(current["rows"]):
        raise ValueError("Repeated current candidates.")
    development_ids = {row["candidate_id"] for row in development["rows"]}
    if len(development_ids) != len(development["rows"]):
        raise ValueError("Repeated development candidates.")
    by_id = {}
    for row in [*current["rows"], *development["rows"]]:
        by_id.setdefault(row["candidate_id"], set()).update(row["entity_ids"])
    aliases = {}
    for inventory in (current["aliases"], development["aliases"]):
        for item, names in inventory.items():
            if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
                raise ValueError("Blocking names must be explicit string lists.")
            aliases.setdefault(item, set()).update(names)
    report = build_blocks(
        [{"candidate_id": cid, "entity_ids": sorted(items)} for cid, items in sorted(by_id.items())],
        {item: sorted(names) for item, names in aliases.items()}, development_ids)
    excluded = set(report["excluded_connected_candidate_ids"]) & primary_ids
    unresolved = {
        row["candidate_id"] for row in current["candidate_metadata"]
        if row["current_metadata_unavailable"] or row["current_english_names_missing"]}
    return {
        "status": "current_frame_overlap_checked_not_selected",
        "blocks": report, "primary_candidates": len(primary_ids),
        "development_candidates": len(development_ids),
        "excluded_primary_candidates": sorted(excluded),
        "primary_candidates_with_unresolved_current_metadata": sorted(unresolved),
        "remaining_before_semantic_and_temporal_eligibility": sorted(primary_ids - excluded - unresolved),
        "interpretation": "Development names can add conservative blocking edges but cannot fill "
        "missing current metadata. No truth, alias-equivalence, independent-label accuracy, "
        "temporal eligibility or final cohort selection is established.",
    }
