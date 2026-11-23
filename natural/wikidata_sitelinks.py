"""Read current reference-navigation links without modifying a frozen claim snapshot."""

from copy import deepcopy
from datetime import datetime
import re

from exposurelab.io import digest


def request(item_ids):
    values = sorted(set(item_ids))
    if not 1 <= len(values) <= 50 or any(not re.fullmatch(r"Q[1-9][0-9]*", item) for item in values):
        raise ValueError("Require one to fifty explicit Wikidata item IDs.")
    return {
        "action": "wbgetentities", "format": "json", "formatversion": "2",
        "ids": "|".join(values), "props": "info|sitelinks", "sitefilter": "enwiki", "maxlag": "5",
    }


def normalize(query, response):
    ids = query["ids"].split("|")
    if query != request(ids):
        raise ValueError("Unexpected sitelink request.")
    if not isinstance(response, dict) or response.get("error") or response.get("warnings"):
        raise ValueError("Service errors or warnings do not establish missing links.")
    entities = response.get("entities")
    if not isinstance(entities, dict) or set(entities) != set(ids):
        raise ValueError("The response must explicitly represent every requested item.")
    results = {}
    for item in ids:
        entity = entities[item]
        if not isinstance(entity, dict) or entity.get("id") != item:
            raise ValueError("Returned item identity differs; do not silently follow a merge.")
        if "missing" in entity:
            results[item] = {
                "item_id": item, "status": "wikidata_item_unavailable",
                "entity": deepcopy(entity), "entity_sha256": digest(entity),
            }
            continue
        if (entity.get("type") != "item" or type(entity.get("lastrevid")) is not int
                or entity["lastrevid"] <= 0 or not isinstance(entity.get("modified"), str)):
            raise ValueError("Navigation metadata requires explicit current revision provenance.")
        modified = datetime.fromisoformat(entity["modified"].replace("Z", "+00:00"))
        if modified.utcoffset() is None:
            raise ValueError("Entity modification time must include a timezone.")
        links = entity.get("sitelinks")
        if not isinstance(links, dict) or set(links) - {"enwiki"}:
            raise ValueError("Expected the requested English-Wikipedia sitelink projection.")
        link = links.get("enwiki")
        if link is not None and (
                link.get("site") != "enwiki" or not isinstance(link.get("title"), str)
                or not link["title"].strip()):
            raise ValueError("Malformed English-Wikipedia title mapping.")
        results[item] = {
            "item_id": item,
            "status": "english_sitelink_recorded" if link else "english_sitelink_not_recorded",
            "revision": entity["lastrevid"], "modified": entity["modified"],
            "sitelink": deepcopy(link), "entity": deepcopy(entity), "entity_sha256": digest(entity),
            "interpretation": "Current navigation metadata only. It does not replace the frozen "
                              "claim record, prove historical page identity, or validate any fact.",
        }
    return results
