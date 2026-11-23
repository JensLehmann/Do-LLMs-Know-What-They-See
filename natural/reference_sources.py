"""Inventory cited source locations without treating citations as verified facts."""
from collections import defaultdict
from urllib.parse import urlsplit

from exposurelab.io import digest
from natural.wikidata_dump import statement_object


def reference_inventory(candidates, selected_ids):
    selected = set(selected_ids)
    if len(selected) != len(selected_ids):
        raise ValueError("The selected candidate inventory must be unique.")
    seen, records = set(), []
    for candidate in candidates:
        cid = candidate["candidate_id"]
        if cid not in selected:
            continue
        if cid in seen:
            raise ValueError("A selected candidate appears twice.")
        seen.add(cid)
        prop = candidate["property_id"]
        statements = []
        for statement in candidate["statements"]:
            if statement["mainsnak"]["property"] != prop:
                raise ValueError("A source statement belongs to another property.")
            obj = statement_object(statement, prop)
            for reference in statement.get("references", []):
                snaks = reference.get("snaks", {})
                urls = []
                for snak in snaks.get("P854", []):
                    if snak.get("snaktype") != "value":
                        continue
                    value = snak.get("datavalue", {}).get("value")
                    if not isinstance(value, str):
                        raise ValueError("A reference URL must remain its original string.")
                    parse_error = None
                    try:
                        parsed = urlsplit(value)
                        host = parsed.hostname.lower() if parsed.hostname else None
                        retrievable = (parsed.scheme in {"http", "https"} and bool(host)
                                       and parsed.username is None and parsed.password is None)
                    except ValueError as error:
                        host, retrievable, parse_error = None, False, str(error)
                    location = {
                        "url": value, "host": host,
                        "retrievable_http": retrievable, "parse_error": parse_error,
                        "wikidata_self_reference": host in {"wikidata.org", "www.wikidata.org"},
                    }
                    urls.append(location)
                statements.append({
                    "statement_id": statement["id"], "statement_sha256": digest(statement),
                    "object_id": obj, "is_sampled_object": obj == candidate["object_id"],
                    "rank": statement["rank"], "qualifiers": statement.get("qualifiers", {}),
                    "reference_sha256": digest(reference), "reference": reference, "urls": urls,
                })
        records.append({
            "candidate_id": cid, "candidate_sha256": digest(candidate),
            "subject_id": candidate["subject_id"], "property_id": prop,
            "sampled_object_id": candidate["object_id"], "relation": candidate["relation"],
            "subject_revision": candidate["subject_revision"],
            "references": statements,
            "status": "source_locations_only_claim_and_answer_validation_pending",
        })
    if seen != selected:
        raise ValueError("The selected frame is missing candidate records.")
    return sorted(records, key=lambda row: row["candidate_id"])


def api_source_plan(inventory, allowed_hosts=("pub.orcid.org", "api.crossref.org")):
    """Group exact public API URLs while retaining every statement/reference membership."""
    groups = defaultdict(list)
    for candidate in inventory:
        for reference in candidate["references"]:
            for source in reference["urls"]:
                if (source["host"] not in allowed_hosts or not source["retrievable_http"]
                        or source["wikidata_self_reference"]):
                    continue
                groups[source["url"]].append({
                    "candidate_id": candidate["candidate_id"],
                    "subject_id": candidate["subject_id"], "property_id": candidate["property_id"],
                    "object_id": reference["object_id"],
                    "is_sampled_object": reference["is_sampled_object"],
                    "rank": reference["rank"], "statement_id": reference["statement_id"],
                    "statement_sha256": reference["statement_sha256"],
                    "reference_sha256": reference["reference_sha256"],
                })
    return [
        {"url": url, "url_sha256": digest(url), "memberships": members,
         "status": "public_source_fetch_pending_no_fact_validation"}
        for url, members in sorted(groups.items())
    ]
