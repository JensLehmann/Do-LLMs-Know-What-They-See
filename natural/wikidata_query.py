"""Build Wikidata sample requests and preserve their entity-data provenance.

Sampling concerns property triples in the requested endpoint graph. It does
not give equal inclusion probabilities to subjects with different numbers of
values, or certify the truth of returned claims. These helpers make no requests.
"""

from copy import deepcopy

from exposurelab.io import digest
from natural.wikidata_dump import ITEM, PROPERTY, statement_object

ENTITY = "http://www.wikidata.org/entity/"
DIRECT = "http://www.wikidata.org/prop/direct/"


def sample_query(properties, *, limit, seed):
    """Use literal properties so the service samples each relation directly."""
    if (not properties or len(properties) != len(set(properties))
            or any(not PROPERTY.fullmatch(p) for p in properties)
            or not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
            or not isinstance(seed, int) or isinstance(seed, bool)
            or not 0 < seed < 2**63):
        raise ValueError("Unique properties, a positive limit and a nonzero int64 seed are required.")
    branches = [
        "{ SERVICE bd:sample {\n"
        f"  ?subject wdt:{p} ?object .\n"
        f"  bd:serviceParam bd:sample.limit {limit} .\n"
        '  bd:serviceParam bd:sample.sampleType "RANDOM" .\n'
        f"  bd:serviceParam bd:sample.seed {seed} .\n"
        f"}} BIND(wdt:{p} AS ?predicate) }}"
        for p in properties
    ]
    return (
        "PREFIX bd: <http://www.bigdata.com/rdf#>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?subject ?predicate ?object WHERE {\n"
        + "\nUNION\n".join(branches) + "\n}\n"
    )


def parse_sample(response, properties):
    """Keep rejected bindings and duplicates explicit alongside item triples."""
    if response.get("error") or set(response.get("head", {}).get("vars", [])) != {
            "subject", "predicate", "object"}:
        raise ValueError("Not a complete subject/predicate/object sample response.")
    rows = response.get("results", {}).get("bindings")
    if not isinstance(rows, list):
        raise ValueError("Sample response lacks bindings.")
    candidates, excluded, seen = [], [], set()
    for position, row in enumerate(rows):
        if set(row) != {"subject", "predicate", "object"}:
            raise ValueError("Sample row has missing or unexpected variables.")
        identifiers = {}
        reason = None
        for role, prefix, pattern in (
                ("subject", ENTITY, ITEM), ("predicate", DIRECT, PROPERTY), ("object", ENTITY, ITEM)):
            term = row[role]
            value = term.get("value", "")
            if (term.get("type") != "uri" or not value.startswith(prefix)
                    or not pattern.fullmatch(value[len(prefix):])):
                reason = f"{role}_is_not_an_expected_item_or_property_iri"
                break
            identifiers[role] = value[len(prefix):]
        if reason is None and identifiers["predicate"] not in properties:
            raise ValueError("Response includes an unrequested property.")
        if reason is not None:
            excluded.append({"position": position, "reason": reason, "binding": deepcopy(row)})
            continue
        key = f"{identifiers['predicate']}:{identifiers['subject']}:{identifiers['object']}"
        if key in seen:
            excluded.append({"position": position, "reason": "duplicate_triple", "binding": deepcopy(row)})
            continue
        seen.add(key)
        candidates.append({
            "candidate_id": key, "subject_id": identifiers["subject"],
            "property_id": identifiers["predicate"], "object_id": identifiers["object"],
            "binding_position": position, "binding_sha256": digest(row),
        })
    return {"candidates": candidates, "excluded_bindings": excluded, "raw_bindings": len(rows)}


def entity_request(item_ids):
    """Request current Wikidata metadata and complete statements in one batch."""
    if (not item_ids or len(item_ids) > 50 or len(set(item_ids)) != len(item_ids)
            or any(not ITEM.fullmatch(item) for item in item_ids)):
        raise ValueError("Request between one and fifty unique item IDs.")
    return {
        "action": "wbgetentities", "ids": "|".join(sorted(item_ids)),
        "props": "info|labels|descriptions|aliases|claims",
        "format": "json", "formatversion": "2", "maxlag": "5",
    }


def normalize_entities(response, item_ids):
    """Reject API-level errors even when the HTTP response reports success."""
    if "error" in response or "errors" in response:
        raise ValueError("Wikidata returned an API error, not entity data.")
    entities = response.get("entities")
    if not isinstance(entities, dict) or set(entities) != set(item_ids):
        raise ValueError("Entity response IDs differ from the requested batch.")
    result = {}
    for item in item_ids:
        entity = entities[item]
        if entity.get("id") != item:
            raise ValueError("Entity ID differs from the response key.")
        if "missing" in entity:
            result[item] = {"item_id": item, "status": "missing_from_entity_api",
                            "entity_json_sha256": digest(entity), "entity": deepcopy(entity)}
            continue
        if (entity.get("type") != "item"
                or not isinstance(entity.get("lastrevid"), int)
                or not isinstance(entity.get("modified"), str)
                or not isinstance(entity.get("claims"), dict)):
            raise ValueError("Entity data lacks item, revision or statement provenance.")
        result[item] = {
            "item_id": item, "status": "retrieved_current_wikidata_entity",
            "revision": entity["lastrevid"], "modified": entity["modified"],
            "entity_json_sha256": digest(entity), "entity": deepcopy(entity),
        }
    return result


def attach_statements(candidate, entities):
    """Record agreement with the retrieved revision without certifying truth."""
    subject = entities[candidate["subject_id"]]
    obj = entities[candidate["object_id"]]
    for role, record in (("subject", subject), ("object", obj)):
        if record["item_id"] != candidate[f"{role}_id"]:
            raise ValueError("Candidate and entity metadata IDs differ.")
        if digest(record["entity"]) != record["entity_json_sha256"]:
            raise ValueError("Entity payload differs from its recorded hash.")
    result = {
        **deepcopy(candidate),
        "subject_record_sha256": digest(subject), "object_record_sha256": digest(obj),
        "subject_metadata_status": subject["status"], "object_metadata_status": obj["status"],
    }
    if subject["status"] != "retrieved_current_wikidata_entity":
        return {**result, "statement_status": "subject_data_unavailable"}
    statements = deepcopy(subject["entity"]["claims"].get(candidate["property_id"], []))
    ranks = {s.get("rank") for s in statements}
    if ranks - {"preferred", "normal", "deprecated"}:
        raise ValueError("Unexpected statement rank.")
    best_rank = "preferred" if "preferred" in ranks else "normal"
    objects = [(statement_object(s, candidate["property_id"]), s["rank"]) for s in statements]
    best = sorted({value for value, rank in objects if value is not None and rank == best_rank})
    nondeprecated = sorted({value for value, rank in objects if value is not None and rank != "deprecated"})
    return {
        **result, "subject_revision": subject["revision"], "statements": statements,
        "best_rank_item_objects": best, "nondeprecated_item_objects": nondeprecated,
        "statement_status": "sampled_value_present_at_best_rank"
        if candidate["object_id"] in best else "query_entity_revision_discrepancy",
    }
