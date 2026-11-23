"""Cached, budgeted access to the public infini-gram evidence indexes.

Counts always describe indexed token occurrences. A zero is undetected evidence,
never a claim that a model did not consume a fact.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request

from exposurelab.io import atomic_json, digest, read_json

ENDPOINT = "https://api.infini-gram.io/"
INDEXES = (
    "v4_olmo-mix-1124_llama",
    "v4_olmo-2-1124-13b-instruct_llama",
    "v4_olmoe-0125-1b-7b-instruct_llama",
    "v4_piletrain_llama",
)


def make_request(index, terms, *, retrieve=False, maxnum=10, max_disp_len=512,
                 max_clause_freq=50000, max_diff_tokens=100):
    if index not in INDEXES or not 1 <= len(terms) <= 2:
        raise ValueError("Use a verified index and one phrase or a two-phrase conjunction.")
    for term in terms:
        if (not isinstance(term, str) or not term.strip() or "\n" in term or
                any(word in ("AND", "OR") for word in term.split())):
            raise ValueError("Phrase contains an unsupported query operator or is empty.")
    if not (1 <= maxnum <= 10 and 1 <= max_disp_len <= 10000
            and 1 <= max_clause_freq <= 500000 and 1 <= max_diff_tokens <= 1000):
        raise ValueError("Query parameters exceed documented limits.")
    result = {"index": index, "query_type": "search_docs" if retrieve else "count",
              "query": " AND ".join(terms)}
    if len(terms) > 1:
        result.update(max_clause_freq=max_clause_freq, max_diff_tokens=max_diff_tokens)
    if retrieve:
        result.update(maxnum=maxnum, max_disp_len=max_disp_len)
    return result


def normalize_response(request, response):
    """Keep blocked/missing evidence explicit and preserve passage identity."""
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("Corpus service returned an error or non-object response.")
    field = "cnt" if request["query_type"] == "search_docs" else "count"
    count = response.get(field)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"Missing or invalid {field} in corpus response.")
    approx = response.get("approx")
    if approx is not None and not isinstance(approx, bool):
        raise ValueError("Invalid approximation flag.")
    documents = []
    for document in response.get("documents", []):
        # Missing blocked status is treated conservatively.
        accessible = document.get("blocked") is False
        spans = document.get("spans")
        valid_spans = isinstance(spans, list) and all(
            isinstance(span, list) and len(span) == 2 and isinstance(span[0], str)
            for span in spans)
        text = "".join(span[0] for span in spans) if accessible and valid_spans else None
        metadata_raw = document.get("metadata")
        try:
            metadata = json.loads(metadata_raw) if isinstance(metadata_raw, str) else metadata_raw
        except json.JSONDecodeError:
            metadata = None
        record = {
            "index": request["index"], "doc_ix": document.get("doc_ix"),
            "blocked": document.get("blocked"), "doc_len": document.get("doc_len"),
            "disp_len": document.get("disp_len"), "needle_offset": document.get("needle_offset"),
            "metadata_raw": metadata_raw, "metadata": metadata,
            "text": text, "text_sha256": digest(text) if text is not None else None,
            "spans": spans if accessible and valid_spans else None,
            "token_ids": document.get("token_ids") if accessible else None,
            "availability": ("blocked" if document.get("blocked") is True else
                             "unknown_access" if not accessible else
                             "retrieved" if text is not None else "missing_text"),
        }
        documents.append(record)
    return {
        "index": request["index"], "query": request["query"], "count": count,
        "count_unit": "indexed_token_phrase_or_proximity_occurrences",
        "approx": approx, "evidence_status": "undetected" if count == 0 else "detected",
        "documents": documents,
        "warnings": [
            "Occurrences are not document counts, semantic fact counts, or consumed exposures.",
            "An exact-looking conjunction zero can depend on the sampling cap.",
            "Retrieved documents are a service sample; completeness is not established.",
        ],
    }


class CorpusCache:
    def __init__(self, root, *, budget=50000, prior_requests=9):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.budget = budget
        self.prior_requests = prior_requests
        if budget <= 0 or not 0 <= prior_requests <= budget:
            raise ValueError("Invalid corpus request budget.")

    def _reserve_request(self):
        # A separate lock survives atomic replacement of the budget JSON.
        with (self.root / "budget.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / "budget.json"
            state = read_json(path) if path.exists() else {
                "budget": self.budget, "used": self.prior_requests,
                "prior_diagnostic_requests": self.prior_requests,
            }
            if state["budget"] != self.budget:
                raise ValueError("Changing an existing request budget requires explicit reassessment.")
            if state["used"] >= self.budget:
                raise RuntimeError("Corpus request budget exhausted.")
            state["used"] += 1
            atomic_json(path, state)
            return state["used"]

    def query(self, request, *, sample=0, retries=2, transport=None):
        if request.get("index") not in INDEXES or request.get("query_type") not in ("count", "search_docs"):
            raise ValueError("Unverified index or unsupported operation.")
        if not isinstance(sample, int) or sample < 0:
            raise ValueError("Sample must be a nonnegative local cache identifier.")
        if request["query_type"] == "count" and sample != 0:
            raise ValueError("Count queries do not take independent retrieval sample identifiers.")
        key = digest({"endpoint": ENDPOINT, "request": request, "sample": sample})
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / f"{key}.json"
            if path.exists():
                record = read_json(path)
                if (record["request"] != request or record["sample"] != sample or
                        digest(record["response"]) != record["response_sha256"]):
                    raise ValueError("Cached corpus-response integrity check failed.")
                return record, normalize_response(request, record["response"])
            for attempt in range(retries + 1):
                number = self._reserve_request()
                started = datetime.now(timezone.utc).isoformat()
                try:
                    if transport is None:
                        wire = urllib.request.Request(
                            ENDPOINT, data=json.dumps(request).encode(),
                            headers={"Content-Type": "application/json",
                                     "User-Agent": "corpus-evidence-research/0.1"})
                        with urllib.request.urlopen(wire, timeout=90) as response:
                            raw = response.read()
                    else:
                        raw = transport(request)
                    response = json.loads(raw)
                    normalized = normalize_response(request, response)
                    record = {
                        "endpoint": ENDPOINT, "request": request, "sample": sample,
                        "request_number": number, "observed_at": started, "http_status": 200,
                        "response": response, "response_sha256": digest(response),
                        "wire_sha256": hashlib.sha256(raw).hexdigest(),
                    }
                    atomic_json(path, record)
                    return record, normalized
                except (urllib.error.URLError, TimeoutError, ValueError) as error:
                    code = getattr(error, "code", None)
                    atomic_json(self.root / f"{key}.attempt-{number}.json", {
                        "request": request, "sample": sample, "observed_at": started,
                        "request_number": number, "error": str(error), "http_status": code,
                    })
                    retryable = code in (429, 500, 502, 503, 504) or (
                        isinstance(error, (urllib.error.URLError, TimeoutError)) and code is None)
                    if not retryable or attempt == retries:
                        raise
                    delay = 2 ** (attempt + 1)
                    retry_after = getattr(error, "headers", {}).get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        delay = max(delay, int(retry_after))
                    if delay > 60:
                        raise RuntimeError(
                            f"Service requests a {delay}-second backoff; resume after that delay."
                        ) from error
                    time.sleep(delay)
        raise RuntimeError("Unreachable corpus-query state.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--index", choices=INDEXES, required=True)
    parser.add_argument("--terms", nargs="+", required=True)
    parser.add_argument("--retrieve", action="store_true")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    request = make_request(args.index, args.terms, retrieve=args.retrieve)
    record, normalized = CorpusCache(args.cache).query(request, sample=args.sample)
    print(json.dumps({
        "request_number": record["request_number"],
        "count": normalized["count"], "approx": normalized["approx"],
        "evidence_status": normalized["evidence_status"],
        "retrieved_documents": len(normalized["documents"]),
    }, indent=2))


if __name__ == "__main__":
    main()
