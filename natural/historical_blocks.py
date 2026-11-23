"""Add historical answer IDs and names to conservative sampling blocks.

All ranks contribute to blocking, including deprecated claims. These additions
do not certify aliases, candidate truth, or a complete set of valid answers.
"""

from collections import Counter
from datetime import datetime
import re

from exposurelab.io import digest


def _item(value):
    if not isinstance(value, str) or not re.fullmatch(r"Q[1-9][0-9]*", value):
        raise ValueError("Expected an explicit Wikidata item ID.")
    return value


def _time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Reference timestamps must include a timezone.")
    return parsed


def historical_additions(references, entity_records, reference_time):
    """Verify historical identities before returning block-only additions."""
    cutoff = _time(reference_time)
    entities, aliases, unavailable = {}, {}, {}
    for record in entity_records:
        item = _item(record["item_id"])
        if item in entities or record["reference_time"] != reference_time:
            raise ValueError("Duplicate entity record or inconsistent reference time.")
        entities[item] = record
        if record["status"] == "entitydata_revision_unavailable_requires_followup":
            unavailable[item] = record["status"]
            continue
        if record["status"] != "retrieved_historical_item":
            raise ValueError("Unrecognized historical retrieval status.")
        entity = record["entity"]
        if (entity["id"] != item or entity["lastrevid"] != record["revid"]
                or digest(entity) != record["entity_json_sha256"]
                or _time(record["timestamp"]) > cutoff):
            raise ValueError("Historical entity identity, checksum or timestamp mismatch.")
        names = []
        for language, label in entity.get("labels", {}).items():
            if language in {"en", "mul"} or language.startswith("en-"):
                names.append(label["value"])
        for language, values in entity.get("aliases", {}).items():
            if language in {"en", "mul"} or language.startswith("en-"):
                names.extend(value["value"] for value in values)
        if any(not isinstance(name, str) for name in names):
            raise ValueError("Historical names must be strings.")
        aliases[item] = sorted({name for name in names if name.strip()})

    candidate_items, unresolved, coverage, ranks = {}, {}, [], Counter()
    for reference in references:
        cid = reference["candidate_id"]
        subject, prop = _item(reference["subject_id"]), reference["property_id"]
        if cid in candidate_items or cid != f"{prop}:{subject}:{_item(reference['object_id'])}":
            raise ValueError("Repeated or inconsistent candidate identity.")
        if reference["status"] != "historical_evidence_only_validation_pending":
            raise ValueError("Unexpected reference record status.")
        subject_record = entities.get(subject)
        if subject_record is None or subject in unavailable:
            candidate_items[cid] = []
            unresolved[cid] = "historical_subject_unavailable"
            continue
        if (reference["subject_reference"]["revid"] != subject_record["revid"]
                or reference["subject_reference"]["entity_json_sha256"]
                != subject_record["entity_json_sha256"]):
            raise ValueError("Candidate reference points to a different historical subject.")
        statements = subject_record["entity"].get("claims", {}).get(prop, [])
        if statements != reference["statements"]:
            raise ValueError("Reference statement subset differs from the historical entity.")
        objects, values = set(), []
        for statement in statements:
            snak = statement["mainsnak"]
            rank = statement["rank"]
            if snak["property"] != prop or rank not in {"normal", "preferred", "deprecated"}:
                raise ValueError("Inconsistent relation or statement rank.")
            ranks[rank] += 1
            if snak["snaktype"] != "value":
                continue
            value = snak.get("datavalue", {})
            if value.get("type") != "wikibase-entityid":
                raise ValueError("Expected entity-valued relation.")
            item = _item(value["value"]["id"])
            objects.add(item)
            values.append({"object_id": item, "rank": rank, "statement_id": statement["id"]})
        if values != reference["object_values_all_ranks"]:
            raise ValueError("Derived historical object inventory differs.")
        candidate_items[cid] = sorted(objects)
        coverage.append({
            "candidate_id": cid, "source_objects": sorted(set(reference["source_objects"])),
            "historical_objects_all_ranks": sorted(objects),
            "historical_objects_outside_source": sorted(objects - set(reference["source_objects"])),
            "historical_objects_without_names": sorted(item for item in objects if not aliases.get(item)),
        })
    return {
        "candidate_item_additions": candidate_items, "historical_names": aliases,
        "unavailable_entities": unavailable, "unresolved_candidates": unresolved,
        "coverage": coverage, "statement_ranks": dict(ranks),
        "reference_time": reference_time,
        "interpretation": "All historical relation values and English/default names are used only "
                          "for conservative blocking, not truth, alias equivalence or eligibility. "
                          "Coverage is limited to the supplied historical records.",
    }
