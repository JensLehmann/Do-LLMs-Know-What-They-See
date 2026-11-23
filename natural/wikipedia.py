"""Read-only, cached historical Wikipedia retrieval with explicit missingness."""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

from exposurelab.io import atomic_json, digest, read_json

ENDPOINT = "https://en.wikipedia.org/w/api.php"


def revisions_request(ids):
    ids = sorted(set(ids))
    if not 1 <= len(ids) <= 50 or any(type(i) is not int or i <= 0 for i in ids):
        raise ValueError("Use one to fifty positive revision IDs.")
    return {"action": "query", "format": "json", "formatversion": "2",
            "prop": "revisions", "revids": "|".join(map(str, ids)),
            "rvprop": "ids|timestamp|sha1", "maxlag": "5"}


def title_request(title):
    """Discover a current page ID without silently following redirects.

    A historical Wikidata sitelink supplies a title, not a stable Wikipedia
    page ID. The resulting mapping is evidence for review, not an assertion
    that the current page has always denoted the intended entity.
    """
    if (not isinstance(title, str) or not title.strip() or title != title.strip()
            or "|" in title or any(ord(char) < 32 for char in title)):
        raise ValueError("Use one nonempty article title without control characters.")
    return {"action": "query", "format": "json", "formatversion": "2",
            "prop": "revisions", "titles": title, "rvprop": "ids|timestamp|sha1",
            "rvlimit": "1", "maxlag": "5"}


def normalize_title(request, response):
    if request != title_request(request["titles"]):
        raise ValueError("Unexpected title-discovery request.")
    records = pages(response)
    if len(records) != 1 or response.get("query", {}).get("redirects"):
        raise ValueError("Title discovery must return one page without redirect resolution.")
    normalized = response.get("query", {}).get("normalized", [])
    if not isinstance(normalized, list) or len(normalized) > 1:
        raise ValueError("Unexpected title normalization.")
    intended = request["titles"]
    if normalized:
        if normalized[0].get("from") != intended:
            raise ValueError("Title normalization refers to a different request.")
        intended = normalized[0]["to"]
    page = records[0]
    if page.get("title") != intended:
        raise ValueError("Returned title differs from the requested/normalized title.")
    base = {"requested_title": request["titles"], "current_title": page["title"],
            "normalization": normalized}
    if "missing" in page or "invalid" in page:
        return {**base, "status": "current_title_unavailable"}
    if page.get("ns") != 0 or type(page.get("pageid")) is not int or page["pageid"] <= 0:
        raise ValueError("Expected an identified Wikipedia article page.")
    revisions = page.get("revisions", [])
    if len(revisions) != 1 or type(revisions[0].get("revid")) is not int:
        raise ValueError("Expected one latest revision for title discovery.")
    return {**base, "status": "current_page_id_located", "page_id": page["pageid"],
            "latest_revid": revisions[0]["revid"],
            "interpretation": "Current title-to-page mapping; historical entity identity remains to be checked."}


def redirect_title_request(title):
    """Request a recorded navigation chain for additional context, not equivalence."""
    return {**title_request(title), "redirects": "1"}


def normalize_redirect_title(request, response):
    if request != redirect_title_request(request["titles"]):
        raise ValueError("Unexpected redirect-discovery request.")
    records = pages(response)
    normalized = response.get("query", {}).get("normalized", [])
    redirects = response.get("query", {}).get("redirects", [])
    if (len(records) != 1 or not isinstance(normalized, list) or len(normalized) > 1
            or not isinstance(redirects, list) or len(redirects) > 5):
        raise ValueError("Unbounded or malformed title navigation.")
    current = request["titles"]
    if normalized:
        if normalized[0].get("from") != current:
            raise ValueError("Title normalization refers to a different request.")
        current = normalized[0]["to"]
    visited = {current}
    for hop in redirects:
        if hop.get("from") != current or not isinstance(hop.get("to"), str):
            raise ValueError("Discontinuous redirect chain.")
        current = hop["to"]
        if current in visited:
            raise ValueError("Redirect cycle.")
        visited.add(current)
    # Reuse the strict page checks after validating the explicit navigation chain.
    mapped = normalize_title(title_request(current), {"query": {"pages": records}})
    return {**mapped, "requested_title": request["titles"], "normalization": normalized,
            "redirect_chain": redirects,
            "interpretation": "Current navigation only. Preserve fragments and verify "
            "historical entity scope; redirects do not prove entity equivalence."}


def historical_request(page_id, reference_time):
    if type(page_id) is not int or page_id <= 0:
        raise ValueError("A discovered positive Wikipedia page ID is required.")
    when = datetime.fromisoformat(reference_time.replace("Z", "+00:00"))
    if when.utcoffset() is None or when.utcoffset().total_seconds() != 0:
        raise ValueError("Reference time must be UTC.")
    return {"action": "query", "format": "json", "formatversion": "2",
            "prop": "revisions", "pageids": str(page_id),
            "rvprop": "ids|timestamp|content|sha1", "rvslots": "main",
            "rvlimit": "1", "rvstart": reference_time, "rvdir": "older", "maxlag": "5"}


def pages(response):
    if not isinstance(response, dict) or response.get("error") or response.get("warnings"):
        raise ValueError("Wikipedia returned an error or warning; do not treat it as missing evidence.")
    result = response.get("query", {}).get("pages", [])
    if not isinstance(result, list):
        raise ValueError("Expected formatversion=2 page records.")
    return result


def normalize_revisions(request, response):
    expected = {int(value) for value in request["revids"].split("|")}
    result = {}
    for page in pages(response):
        for revision in page.get("revisions", []):
            revid = revision["revid"]
            if revid not in expected or revid in result:
                raise ValueError("Unexpected or duplicated revision identity.")
            result[revid] = {
                "status": "located", "revid": revid, "page_id": page["pageid"],
                "namespace": page["ns"], "current_title": page["title"],
                "timestamp": revision["timestamp"], "sha1": revision.get("sha1"),
            }
    bad = response.get("query", {}).get("badrevids", {})
    if isinstance(bad, dict):
        bad = list(bad.values())
    if not isinstance(bad, list):
        raise ValueError("Unexpected invalid-revision representation.")
    for row in bad:
        revid = int(row["revid"])
        if revid not in expected or revid in result:
            raise ValueError("Invalid-revision identity mismatch.")
        result[revid] = {"status": "unavailable_source_revision", "revid": revid}
    for revid in expected - result.keys():
        result[revid] = {"status": "source_revision_not_returned", "revid": revid}
    return result


def normalize_historical(request, response):
    requested_id = int(request["pageids"])
    result = pages(response)
    if len(result) != 1:
        raise ValueError("A one-page historical query must return one page record.")
    page = result[0]
    if "missing" in page or "invalid" in page:
        return {"status": "page_unavailable", "page_id": requested_id}
    if page["pageid"] != requested_id or page["ns"] != 0:
        raise ValueError("Historical page identity or namespace differs.")
    revisions = page.get("revisions", [])
    if not revisions:
        return {"status": "no_revision_at_reference_time", "page_id": requested_id,
                "current_title": page["title"]}
    if len(revisions) != 1:
        raise ValueError("Expected one latest revision at the reference time.")
    revision = revisions[0]
    timestamp = datetime.fromisoformat(revision["timestamp"].replace("Z", "+00:00"))
    reference = datetime.fromisoformat(request["rvstart"].replace("Z", "+00:00"))
    if timestamp > reference:
        raise ValueError("Wikipedia returned content newer than the reference time.")
    base = {"page_id": requested_id, "current_title": page["title"],
            "reference_time": request["rvstart"], "revid": revision["revid"],
            "timestamp": revision["timestamp"], "parentid": revision.get("parentid"),
            "revision_sha1": revision.get("sha1")}
    slots = revision.get("slots", {})
    if any(flag in revision for flag in ("texthidden", "suppressed")):
        return {**base, "status": "content_unavailable"}
    main = slots.get("main", {})
    content = main.get("content")
    if not isinstance(content, str):
        return {**base, "status": "content_unavailable"}
    if main.get("contentmodel") != "wikitext":
        return {**base, "status": "unsupported_content_model"}
    # For these article pages, require the single main slot before comparing
    # revision SHA1 to its content; multi-slot revision hashing differs.
    if set(slots) != {"main"}:
        raise ValueError("Unexpected multiple content slots.")
    observed_sha1 = hashlib.sha1(content.encode("utf-8")).hexdigest()
    if observed_sha1 != revision.get("sha1"):
        raise ValueError("Wikipedia content SHA1 does not match its revision.")
    return {**base, "status": "retrieved_historical_wikitext",
            "content": content, "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            "redirect": content.lstrip().lower().startswith("#redirect"),
            "interpretation": "Revision text is reference evidence, not automatic fact validation."}


class WikipediaCache:
    def __init__(self, root, *, budget=10000, interval=1.0, prior_requests=1):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.budget, self.interval, self.prior_requests = budget, interval, prior_requests
        if budget < 1 or interval < 0 or not 0 <= prior_requests <= budget:
            raise ValueError("Invalid Wikipedia request limits.")

    def reserve(self):
        with (self.root / "budget.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / "budget.json"
            state = read_json(path) if path.exists() else {
                "budget": self.budget, "used": self.prior_requests, "last_request": 0}
            if state["budget"] != self.budget:
                raise ValueError("Existing request budget differs.")
            if state["used"] >= self.budget:
                raise RuntimeError("Wikipedia request budget exhausted.")
            delay = max(0, state["last_request"] + self.interval - time.time())
            if delay > 60:
                raise RuntimeError("Rate-limit clock requires investigation before resuming.")
            time.sleep(delay)
            state.update(used=state["used"] + 1, last_request=time.time())
            atomic_json(path, state)
            return state["used"]

    def query(self, request, *, transport=None):
        if (request.get("action") != "query" or request.get("prop") != "revisions"
                or request.get("maxlag") != "5"):
            raise ValueError("Only guarded, read-only revision queries are allowed.")
        key = digest({"endpoint": ENDPOINT, "request": request})
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / f"{key}.json"
            if path.exists():
                cached = read_json(path)
                if (cached["request"] != request or cached["endpoint"] != ENDPOINT
                        or digest(cached["response"]) != cached["response_sha256"]):
                    raise ValueError("Cached Wikipedia response identity mismatch.")
                pages(cached["response"])
                return cached
            number = self.reserve()
            url = ENDPOINT + "?" + urllib.parse.urlencode(request)
            observed = datetime.now(timezone.utc).isoformat()
            try:
                if transport is None:
                    wire = urllib.request.Request(url, headers={
                        "User-Agent": "historical-reference-research/0.1"})
                    with urllib.request.urlopen(wire, timeout=45) as connection:
                        raw = connection.read()
                else:
                    raw = transport(request)
                response = json.loads(raw)
                pages(response)
            except (urllib.error.URLError, TimeoutError, ValueError) as error:
                atomic_json(self.root / f"{key}.attempt-{number}.json", {
                    "request": request, "request_number": number, "observed_at": observed,
                    "error": str(error), "http_status": getattr(error, "code", None),
                    "retry_after": getattr(error, "headers", {}).get("Retry-After")
                                   if getattr(error, "headers", None) else None,
                    "response": locals().get("response"),
                })
                # Do not silently retry a maxlag error or rate limit. A caller
                # can resume against the same durable cache after investigation.
                raise
            record = {"endpoint": ENDPOINT, "request": request, "request_number": number,
                      "observed_at": observed, "response": response,
                      "response_sha256": digest(response),
                      "wire_sha256": hashlib.sha256(raw).hexdigest()}
            atomic_json(path, record)
            return record
