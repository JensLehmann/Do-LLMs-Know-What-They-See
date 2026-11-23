"""Cache historical Wikidata item revisions without treating KG claims as truth."""

from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from exposurelab.io import atomic_json, digest, read_json

ENDPOINT = "https://www.wikidata.org/w/api.php"


class ServiceBusy(RuntimeError):
    """Backpressure requires waiting, not a missing-reference label."""

    def __init__(self, message, retry_after=60):
        super().__init__(message)
        self.retry_after = max(60, float(retry_after))


def historical_request(item_id, reference_time):
    if not re.fullmatch(r"Q[1-9][0-9]*", item_id):
        raise ValueError("A Wikidata item ID is required.")
    when = datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
    if when.utcoffset() is None or when.utcoffset().total_seconds() != 0:
        raise ValueError("Reference time must be UTC.")
    return {
        "action": "query", "format": "json", "formatversion": "2",
        "prop": "revisions", "titles": item_id,
        "rvprop": "ids|timestamp|content|sha1", "rvslots": "main",
        "rvlimit": "1", "rvstart": reference_time, "rvdir": "older", "maxlag": "5",
    }


def check_response(response):
    if not isinstance(response, dict):
        raise ValueError("Expected an API object.")
    error = response.get("error")
    if error:
        if error.get("code") in {"maxlag", "ratelimited", "readonly"}:
            raise ServiceBusy(json.dumps(error, sort_keys=True))
        raise ValueError("Wikidata API error: " + json.dumps(error, sort_keys=True))
    if response.get("warnings"):
        raise ValueError("Wikidata API warning: " + json.dumps(response["warnings"]))
    pages = response.get("query", {}).get("pages")
    if not isinstance(pages, list) or len(pages) != 1:
        raise ValueError("Expected exactly one page in formatversion=2.")
    return pages[0]


def sha1_hex(value):
    if not isinstance(value, str):
        raise ValueError("Missing revision SHA1.")
    if re.fullmatch("[0-9a-f]{40}", value):
        return value
    if not re.fullmatch("[0-9a-z]{1,31}", value):
        raise ValueError("Invalid revision SHA1 representation.")
    number = int(value, 36)
    if number >= 2 ** 160:
        raise ValueError("Revision SHA1 exceeds 160 bits.")
    return f"{number:040x}"


def normalize(request, response):
    page = check_response(response)
    item_id = request["titles"]
    if page.get("title") != item_id or page.get("ns") != 0:
        raise ValueError("Historical item identity or namespace differs.")
    if "missing" in page or "invalid" in page:
        return {"status": "item_unavailable", "item_id": item_id}
    revisions = page.get("revisions", [])
    if not revisions:
        return {"status": "no_revision_at_reference_time", "item_id": item_id}
    if len(revisions) != 1:
        raise ValueError("Expected one latest revision at the requested time.")
    revision = revisions[0]
    observed = datetime.fromisoformat(revision["timestamp"].replace("Z", "+00:00"))
    reference = datetime.fromisoformat(request["rvstart"].replace("Z", "+00:00"))
    if observed.utcoffset() is None or observed > reference:
        raise ValueError("Revision is newer than the reference time.")
    base = {
        "item_id": item_id, "page_id": page["pageid"], "revid": revision["revid"],
        "timestamp": revision["timestamp"], "reference_time": request["rvstart"],
        "revision_sha1": revision.get("sha1"),
    }
    if any(flag in revision for flag in ("texthidden", "suppressed")):
        return {**base, "status": "content_unavailable"}
    slots = revision.get("slots", {})
    if set(slots) != {"main"}:
        raise ValueError("Expected one main content slot.")
    slot = slots["main"]
    content = slot.get("content")
    if not isinstance(content, str):
        return {**base, "status": "content_unavailable"}
    if hashlib.sha1(content.encode()).hexdigest() != sha1_hex(revision.get("sha1")):
        raise ValueError("Revision content checksum differs.")
    if slot.get("contentmodel") != "wikibase-item":
        return {**base, "status": "unsupported_or_redirect_content",
                "contentmodel": slot.get("contentmodel"), "content": content}
    entity = json.loads(content)
    if entity.get("redirect"):
        return {**base, "status": "historical_redirect_requires_review", "entity": entity}
    if entity.get("id") != item_id or entity.get("type") != "item":
        raise ValueError("Content entity identity differs.")
    if not isinstance(entity.get("claims", {}), dict):
        raise ValueError("Malformed entity claims.")
    return {**base, "status": "retrieved_historical_item", "entity": entity,
            "content_sha256": hashlib.sha256(content.encode()).hexdigest()}


def candidate_reference(candidate, subject_record, object_records):
    """Keep every rank, qualifier and reference; do not apply wdt-style collapse."""
    row = {**candidate, "status": "historical_evidence_only_validation_pending",
           "subject_reference": {k: v for k, v in subject_record.items() if k != "entity"},
           "object_reference_statuses": {key: value["status"] for key, value in object_records.items()}}
    if subject_record["item_id"] != candidate["subject_id"]:
        raise ValueError("Reference belongs to another candidate subject.")
    if subject_record["status"] != "retrieved_historical_item":
        return row
    entity, prop = subject_record["entity"], candidate["property_id"]
    statements = entity.get("claims", {}).get(prop, [])
    values = []
    for statement in statements:
        snak = statement["mainsnak"]
        if snak["property"] != prop or statement["rank"] not in {"normal", "preferred", "deprecated"}:
            raise ValueError("Unexpected property or rank.")
        if snak["snaktype"] == "value" and snak.get("datatype") == "wikibase-item":
            value = snak["datavalue"]["value"]
            if value.get("entity-type") != "item" or not re.fullmatch(
                    r"Q[1-9][0-9]*", value.get("id", "")):
                raise ValueError("Malformed item value.")
            values.append({"object_id": value["id"], "rank": statement["rank"],
                           "statement_id": statement["id"]})
    return {
        **row, "subject_label": english_context_label(entity),
        "subject_description": entity.get("descriptions", {}).get("en"),
        "subject_aliases": entity.get("aliases", {}).get("en", []),
        "subject_types": entity.get("claims", {}).get("P31", []),
        "statements": statements, "object_values_all_ranks": values,
        "candidate_present_in_any_rank": any(v["object_id"] == candidate["object_id"] for v in values),
        "interpretation": "Presence is not validity. Absence is not proof of falsity. "
        "Review all ranks, qualifiers, temporal scope, references and alternative answers.",
    }


def english_context_label(entity):
    """Use the English label or Wikidata's multilingual default, with its language."""
    for language in ("en", "mul"):
        label = entity.get("labels", {}).get(language)
        if label is not None:
            if (label.get("language") != language or not isinstance(label.get("value"), str)
                    or not label["value"].strip()):
                raise ValueError("Invalid labeled entity name.")
            return label
    return None


class HistoricalCache:
    def __init__(self, root, *, budget, interval):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if budget < 1 or interval < 1:
            raise ValueError("Use a positive budget and at least one second between requests.")
        self.budget, self.interval = budget, interval

    def query(self, request, *, transport=None):
        if request != historical_request(request["titles"], request["rvstart"]):
            raise ValueError("Only exact guarded historical requests are allowed.")
        key = digest({"endpoint": ENDPOINT, "request": request})
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / f"{key}.json"
            if path.exists():
                record = read_json(path)
                if (record["request"] != request or record["endpoint"] != ENDPOINT
                        or digest(record["response"]) != record["response_sha256"]):
                    raise ValueError("Cached response checksum or request differs.")
                normalize(request, record["response"])
                return record
            with (self.root / "budget.lock").open("a") as budget_lock:
                fcntl.flock(budget_lock, fcntl.LOCK_EX)
                budget_path = self.root / "budget.json"
                state = read_json(budget_path) if budget_path.exists() else {
                    "budget": self.budget, "used": 0, "last_request": 0, "not_before": 0}
                if state["budget"] != self.budget or state["used"] >= self.budget:
                    raise RuntimeError("Request budget differs or is exhausted.")
                wait = max(state["last_request"] + self.interval,
                           state.get("not_before", 0)) - time.time()
                if wait > 60:
                    raise ServiceBusy("Cache is observing service backoff.", wait)
                if wait > 0:
                    time.sleep(wait)
                state.update(used=state["used"] + 1, last_request=time.time())
                atomic_json(budget_path, state)
            try:
                if transport is None:
                    url = ENDPOINT + "?" + urllib.parse.urlencode(request)
                    wire = urllib.request.Request(url, headers={
                        "User-Agent": "historical-fact-reference-research/0.1"})
                    try:
                        with urllib.request.urlopen(wire, timeout=60) as connection:
                            raw = connection.read(32 * 1024 * 1024 + 1)
                    except urllib.error.HTTPError as error:
                        if error.code in {429, 503}:
                            raise ServiceBusy(
                                f"HTTP {error.code}", error.headers.get("Retry-After", 60)) from error
                        raise
                    if len(raw) > 32 * 1024 * 1024:
                        raise ValueError("Historical item response exceeds 32 MiB.")
                    response = json.loads(raw)
                else:
                    response = transport(request)
                normalize(request, response)
            except Exception as error:
                atomic_json(self.root / f"{key}.attempt-{state['used']}.json", {
                    "request": request, "request_number": state["used"],
                    "error": f"{type(error).__name__}: {error}"})
                if isinstance(error, ServiceBusy):
                    with (self.root / "budget.lock").open("a") as budget_lock:
                        fcntl.flock(budget_lock, fcntl.LOCK_EX)
                        latest = read_json(budget_path)
                        latest["not_before"] = max(
                            latest.get("not_before", 0), time.time() + error.retry_after)
                        atomic_json(budget_path, latest)
                raise
            record = {"endpoint": ENDPOINT, "request": request, "response": response,
                      "response_sha256": digest(response)}
            atomic_json(path, record)
            return record
