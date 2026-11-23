"""Historical Wikidata retrieval through cached REST history and EntityData.

History pagination proves which visible revision precedes the reference date.
This does not use WDQS or approximate a revision from another item's ID.
"""

from datetime import datetime, timezone
import fcntl
import html
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from exposurelab.io import atomic_json, digest, read_json
from natural.wikidata_history import ServiceBusy

ORIGIN = "https://www.wikidata.org"


def unavailable_entitydata(url, status, body):
    """Recognize the server's exact unavailable-revision error, not any HTTP 400."""
    parsed = urllib.parse.urlsplit(url)
    item = re.fullmatch(r"/wiki/Special:EntityData/(Q[1-9][0-9]*)\.json", parsed.path)
    query = urllib.parse.parse_qs(parsed.query)
    revision = query.get("revision", [])
    if (status not in {400, 404} or parsed.netloc != "www.wikidata.org"
            or item is None or set(query) != {"revision"} or len(revision) != 1
            or not re.fullmatch("[1-9][0-9]*", revision[0])):
        return None
    message = f"Can't show revision {revision[0]} of entity {item[1]}."
    if message not in html.unescape(body):
        return None
    return {"retrieval_status": "entitydata_revision_unavailable",
            "http_status": status, "item_id": item[1], "revid": int(revision[0]),
            "message": message, "error_body": body,
            "interpretation": "This endpoint could not show the selected revision. "
            "No inference of falsehood, deletion, or redirect equivalence is made."}


def valid_url(url, item_id):
    parsed = urllib.parse.urlsplit(url)
    prefix = f"/w/rest.php/v1/page/{item_id}/history"
    if (parsed.scheme != "https" or parsed.netloc != "www.wikidata.org"
            or parsed.fragment or parsed.path != prefix):
        raise ValueError("History pagination escaped the requested item/endpoint.")
    params = urllib.parse.parse_qs(parsed.query, strict_parsing=True)
    if params and (set(params) != {"older_than"} or len(params["older_than"]) != 1
                   or not re.fullmatch("[1-9][0-9]*", params["older_than"][0])):
        raise ValueError("Unexpected history pagination parameters.")
    return url


def choose_revision(page, reference_time, *, preceding=None):
    rows = page.get("revisions")
    if not isinstance(rows, list):
        raise ValueError("Missing REST revision list.")
    cutoff = datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
    previous, seen = preceding, set()
    for row in rows:
        timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
        if (timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0
                or type(row["id"]) is not int or row["id"] <= 0):
            raise ValueError("Invalid revision identity/timestamp.")
        if row["id"] in seen or (previous is not None and row["id"] >= previous["id"]):
            raise ValueError("Revision sequence is not strictly descending.")
        if previous and timestamp > datetime.fromisoformat(previous["timestamp"].replace("Z", "+00:00")):
            raise ValueError("Backdated/imported revision order requires manual review.")
        seen.add(row["id"])
        if timestamp <= cutoff:
            return row
        previous = row
    return None


def verify_entity(response, item_id, revision, reference_time):
    entities = response.get("entities", {})
    if set(entities) != {item_id}:
        raise ValueError("EntityData redirected or returned a different item.")
    entity = entities[item_id]
    if ("missing" in entity or entity.get("id") != item_id or entity.get("type") != "item"
            or entity.get("lastrevid") != revision["id"]
            or entity.get("modified") != revision["timestamp"]
            or entity["modified"] > reference_time):
        raise ValueError("Entity content does not match the selected historical revision.")
    return {
        "status": "retrieved_historical_item", "item_id": item_id,
        "page_id": entity.get("pageid"), "revid": revision["id"],
        "timestamp": revision["timestamp"], "reference_time": reference_time,
        "entity": entity, "entity_json_sha256": digest(entity),
        "route": "rest_history_then_exact_entitydata_revision",
    }


class RestHistoryCache:
    def __init__(self, root, *, budget, interval, maximum_pages):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if budget < 1 or interval < 1 or maximum_pages < 1:
            raise ValueError("Invalid REST resource limits.")
        self.budget, self.interval, self.maximum_pages = budget, interval, maximum_pages

    def get(self, url, *, transport=None):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "www.wikidata.org" or parsed.fragment:
            raise ValueError("Unexpected remote origin.")
        allowed = (re.fullmatch(r"/w/rest.php/v1/page/Q[1-9][0-9]*/history", parsed.path)
                   or re.fullmatch(r"/wiki/Special:EntityData/Q[1-9][0-9]*\.json", parsed.path))
        if not allowed:
            raise ValueError("Only history and item-data endpoints are allowed.")
        key = digest(url)
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / f"{key}.json"
            if path.exists():
                cached = read_json(path)
                if cached["url"] != url or digest(cached["response"]) != cached["response_sha256"]:
                    raise ValueError("Cached REST response changed.")
                return cached
            with (self.root / "budget.lock").open("a") as lock_budget:
                fcntl.flock(lock_budget, fcntl.LOCK_EX)
                state_path = self.root / "budget.json"
                state = read_json(state_path) if state_path.exists() else {
                    "budget": self.budget, "used": 0, "last_request": 0, "not_before": 0}
                if state["budget"] != self.budget or state["used"] >= self.budget:
                    raise RuntimeError("REST request budget differs or is exhausted.")
                wait = max(state["last_request"] + self.interval, state["not_before"]) - time.time()
                if wait > 60:
                    raise ServiceBusy("REST service backoff is active.", wait)
                if wait > 0:
                    time.sleep(wait)
                state.update(used=state["used"] + 1, last_request=time.time())
                atomic_json(state_path, state)
            try:
                if transport:
                    response = transport(url)
                else:
                    request = urllib.request.Request(url, headers={
                        "User-Agent": "historical-fact-reference-research/0.1"})
                    try:
                        with urllib.request.urlopen(request, timeout=60) as stream:
                            raw = stream.read(32 * 1024 * 1024 + 1)
                    except urllib.error.HTTPError as error:
                        if error.code in {429, 503}:
                            raise ServiceBusy(
                                f"REST HTTP {error.code}", error.headers.get("Retry-After", 60)) from error
                        body = error.read(64 * 1024).decode("utf-8", errors="replace")
                        response = unavailable_entitydata(url, error.code, body)
                        if response is None:
                            raise
                    else:
                        if len(raw) > 32 * 1024 * 1024:
                            raise ValueError("REST response exceeds 32 MiB.")
                        response = json.loads(raw)
                if not isinstance(response, dict) or response.get("error"):
                    raise ValueError("Invalid REST response.")
            except Exception as error:
                atomic_json(self.root / f"{key}.attempt-{state['used']}.json", {
                    "url": url, "error": f"{type(error).__name__}: {error}"})
                if isinstance(error, ServiceBusy):
                    with (self.root / "budget.lock").open("a") as lock_budget:
                        fcntl.flock(lock_budget, fcntl.LOCK_EX)
                        current = read_json(state_path)
                        current["not_before"] = max(
                            current["not_before"], time.time() + error.retry_after)
                        atomic_json(state_path, current)
                raise
            record = {"url": url, "response": response, "response_sha256": digest(response),
                      "observed_at": datetime.now(timezone.utc).isoformat()}
            atomic_json(path, record)
            return record

    def historical(self, item_id, reference_time, *, transport=None, maximum_seconds=300):
        if not re.fullmatch(r"Q[1-9][0-9]*", item_id):
            raise ValueError("Invalid item ID.")
        when = datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
        if when.utcoffset() is None or when.utcoffset().total_seconds() != 0:
            raise ValueError("Reference time must be UTC.")
        url = ORIGIN + f"/w/rest.php/v1/page/{item_id}/history"
        records, urls, previous = [], set(), None
        started = time.monotonic()
        for _ in range(self.maximum_pages):
            if time.monotonic() - started >= maximum_seconds - 60:
                raise TimeoutError("Historical item lookup reached its time bound.")
            valid_url(url, item_id)
            if url in urls:
                raise ValueError("History pagination cycle.")
            urls.add(url)
            record = self.get(url, transport=transport)
            page = record["response"]
            records.append({"url": url, "response_sha256": record["response_sha256"]})
            selected = choose_revision(page, reference_time, preceding=previous)
            if selected is not None:
                if time.monotonic() - started >= maximum_seconds - 60:
                    raise TimeoutError("Insufficient time for the selected revision content.")
                content_url = ORIGIN + f"/wiki/Special:EntityData/{item_id}.json?revision={selected['id']}"
                content = self.get(content_url, transport=transport)
                if content["response"].get("retrieval_status") == "entitydata_revision_unavailable":
                    failure = content["response"]
                    if failure["item_id"] != item_id or failure["revid"] != selected["id"]:
                        raise ValueError("Unavailable-revision response has a different identity.")
                    return {
                        "item_id": item_id, "revid": selected["id"],
                        "timestamp": selected["timestamp"], "reference_time": reference_time,
                        "status": "entitydata_revision_unavailable_requires_followup",
                        "history_pages": records, "content_url": content_url,
                        "content_response_sha256": content["response_sha256"],
                        "failure": failure,
                    }
                return {
                    **verify_entity(content["response"], item_id, selected, reference_time),
                    "history_pages": records, "content_url": content_url,
                    "content_response_sha256": content["response_sha256"],
                }
            rows = page["revisions"]
            older = page.get("older")
            if not older:
                return {"item_id": item_id, "status": "no_visible_revision_at_reference_time",
                        "reference_time": reference_time, "history_pages": records}
            if not rows:
                raise ValueError("Empty history page with an older continuation.")
            next_url = valid_url(older, item_id)
            cursor = urllib.parse.parse_qs(urllib.parse.urlsplit(next_url).query).get("older_than")
            if cursor != [str(rows[-1]["id"])]:
                raise ValueError("History continuation does not follow its last revision.")
            previous, url = rows[-1], next_url
        return {"item_id": item_id, "status": "history_page_limit_requires_followup",
                "reference_time": reference_time, "history_pages": records,
                "interpretation": "Unresolved retrieval limit, never a false fact or an exclusion rule."}
