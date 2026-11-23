"""Extract inspectable source fields without accepting candidate facts."""
import re
from urllib.parse import unquote, urlsplit


def source_record(url, payload):
    """Check the API response's own identity before extracting literal fields."""
    location = urlsplit(url)
    if location.hostname == "pub.orcid.org":
        match = re.fullmatch(
            r"/v3\.0(?:_rc1)?/(\d{4}-\d{4}-\d{4}-\d{3}[\dX])/education/(\d+)",
            location.path)
        if match is None:
            raise ValueError("Unsupported ORCID source path.")
        holder, code = match.groups()
        expected_path = f"/{holder}/education/{code}"
        if (payload.get("path") != expected_path or payload.get("put-code") != int(code)
                or payload.get("visibility") != "public"):
            raise ValueError("ORCID identity or public visibility does not match the requested record.")
        return {
            "source_kind": "orcid_education",
            "record_holder_orcid": holder,
            "record_path": expected_path,
            "fields": {key: payload.get(key) for key in [
                "organization", "department-name", "role-title", "start-date", "end-date",
                "created-date", "last-modified-date", "external-ids", "url",
            ]},
            "assertion_source": payload.get("source"),
            "identity_limit": "The assertion source identifies the submitter, not necessarily the record holder.",
        }
    if location.hostname == "api.crossref.org":
        prefix = "/v1/works/"
        if not location.path.startswith(prefix):
            raise ValueError("Unsupported Crossref source path.")
        doi = unquote(location.path[len(prefix):])
        message = payload.get("message", {})
        if (payload.get("status") != "ok" or payload.get("message-type") != "work"
                or not isinstance(message.get("DOI"), str)
                or message["DOI"].casefold() != doi.casefold()):
            raise ValueError("Crossref work identity does not match the requested DOI.")
        return {
            "source_kind": "crossref_work", "doi": message["DOI"],
            "fields": {key: message.get(key) for key in [
                "title", "subtitle", "container-title", "type", "author", "editor", "publisher",
                "published", "published-print", "published-online", "issued",
                "created", "deposited", "indexed", "ISBN", "ISSN", "relation", "resource", "URL",
            ]},
            "identity_limit": "Work and container titles, authors and editors remain distinct.",
        }
    raise ValueError("Unsupported source API.")


def external_values(entity, prop):
    """Retain ranks; a deprecated identifier is not silently promoted to current."""
    return [
        {"value": row["mainsnak"]["datavalue"]["value"], "rank": row["rank"],
         "statement_id": row.get("id")}
        for row in entity.get("claims", {}).get(prop, [])
        if row["mainsnak"].get("snaktype") == "value"
        and row["mainsnak"].get("datatype") == "external-id"
    ]


def subject_identifier_check(record, entity):
    if record["source_kind"] == "orcid_education":
        prop, observed = "P496", record["record_holder_orcid"]
    elif record["source_kind"] == "crossref_work":
        prop, observed = "P356", record["doi"]
    else:
        raise ValueError("Unsupported source kind.")
    values = external_values(entity, prop)
    matches = [row for row in values if str(row["value"]).casefold() == observed.casefold()]
    current = [row for row in matches if row["rank"] != "deprecated"]
    return {
        "property_id": prop, "source_identifier": observed, "wikidata_identifiers": values,
        "matching_statements": matches,
        "status": ("nondeprecated_identifier_match" if current else
                   "deprecated_identifier_only" if matches else
                   "identifier_mismatch" if values else "identifier_missing"),
        "interpretation": "Identifier agreement is an identity cross-check, not independent proof of relation truth.",
    }
