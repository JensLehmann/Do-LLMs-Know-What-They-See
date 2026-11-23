"""Alias-union retrieval and paired contexts from infini-gram pointer frames.

Sampling probabilities refer to the returned pointer frame. An approximate
query does not expose its first-stage sampling probabilities, so its pointer
sample cannot support corpus-wide semantic totals.
"""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import urllib.request

from exposurelab.io import atomic_json, digest, read_json
from natural.corpus import CorpusCache, ENDPOINT, INDEXES, make_request, normalize_response


def find_cnf_request(index, subject_forms, object_forms, *, max_diff_tokens=100,
                     max_clause_freq=50000):
    clauses = []
    for forms in (subject_forms, object_forms):
        if not isinstance(forms, list) or not forms:
            raise ValueError("Each entity needs at least one name form.")
        if len(set(forms)) > 4:
            raise ValueError("The endpoint permits at most four terms per clause.")
        for form in forms:
            make_request(index, [form])
            if form != form.strip() or "\r" in form:
                raise ValueError("Name forms must have unambiguous whitespace.")
        clauses.append(sorted(set(forms)))
    # make_request checks the public endpoint's parameter limits.
    request = make_request(index, [clauses[0][0], clauses[1][0]],
                           max_diff_tokens=max_diff_tokens,
                           max_clause_freq=max_clause_freq)
    # This endpoint gives OR higher precedence than AND.
    request.update(query_type="find_cnf",
                   query=" AND ".join(" OR ".join(forms) for forms in clauses))
    return request


def find_cnf_requests(index, subject_forms, object_forms, **settings):
    """Cover every selected name using bounded clauses; never truncate aliases."""
    clauses = []
    for forms in (subject_forms, object_forms):
        if not isinstance(forms, list) or not forms:
            raise ValueError("Each entity needs at least one name form.")
        ordered = sorted(set(forms))
        clauses.append([ordered[i:i + 4] for i in range(0, len(ordered), 4)])
    return [find_cnf_request(index, subject, obj, **settings)
            for subject in clauses[0] for obj in clauses[1]]


def normalize_cnf(response):
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("Invalid CNF response.")
    count, approx = response.get("cnt"), response.get("approx")
    shards, ids = response.get("ptrs_by_shard"), response.get("token_ids")
    if (type(count) is not int or count < 0 or type(approx) is not bool
            or not isinstance(shards, list) or (not shards and count != 0)):
        raise ValueError("Missing count, approximation status or pointer shards.")
    if (not isinstance(ids, list) or len(ids) != 2
            or any(not isinstance(clause, list) or not clause for clause in ids)
            or any(not isinstance(term, list) or not term
                   or any(type(i) is not int or i < 0 for i in term)
                   for clause in ids for term in clause)):
        raise ValueError("Missing two-clause query-token identity.")
    pointers = []
    entries = 0
    for shard, values in enumerate(shards):
        if (not isinstance(values, list)
                or any(type(ptr) is not int or ptr < 0 for ptr in values)):
            raise ValueError("Invalid pointer within a shard.")
        entries += len(values)
        pointers.extend((shard, ptr) for ptr in set(values))
    return {
        "declared_count": count, "approx": approx,
        "pointers": sorted(pointers), "returned_pointer_count": len(pointers),
        "returned_pointer_entries": entries, "duplicate_pointer_entries": entries - len(pointers),
        "query_token_ids": ids,
        "count_matches_pointer_frame": count == len(pointers),
        "complete_frame_by_api": not approx and count == len(pointers),
        "count_unit": "API CNF match pointers, not deduplicated documents or facts",
    }


def union_pointer_frames(frames):
    """Union observed pointers, with no summed estimate for overlapping queries."""
    if not frames:
        raise ValueError("At least one clause frame is required.")
    pointers = sorted({tuple(pair) for frame in frames for pair in frame["pointers"]})
    complete = all(frame["complete_frame_by_api"] for frame in frames)
    return {
        "pointers": pointers, "returned_pointer_count": len(pointers),
        "returned_pointer_entries": sum(frame["returned_pointer_entries"] for frame in frames),
        "within_query_duplicate_entries": sum(frame["duplicate_pointer_entries"] for frame in frames),
        "between_query_duplicate_pointers": sum(len(frame["pointers"]) for frame in frames) - len(pointers),
        "approx": any(frame["approx"] for frame in frames),
        "complete_frame_by_api": complete,
        "exact_union_pointer_count": len(pointers) if complete else None,
        "query_count": len(frames),
        "declared_counts_by_query": [frame["declared_count"] for frame in frames],
        "count_unit": "Distinct returned match pointers across clause queries; not documents or facts",
    }


def sample_pointers(frame, n, seed):
    if type(n) is not int or n < 1:
        raise ValueError("Sample size must be positive.")
    population = len(frame["pointers"])
    size = min(n, population)
    # A common random priority couples overlapping condition frames without
    # making their labels or passage contents part of selection.
    ordered = sorted(frame["pointers"], key=lambda pair: (
        hashlib.sha256(f"{seed}:{pair[0]}:{pair[1]}".encode()).digest(), pair))
    return [
        {"sample_order": order, "shard": shard, "pointer": pointer,
         "frame_size": population, "sample_size": size,
         "conditional_inclusion_probability": size / population,
         "corpus_inclusion_probability": (
             size / population if frame["complete_frame_by_api"] else None)}
        for order, (shard, pointer) in enumerate(ordered[:size])
    ]


def pointer_request(find_request, frame, sample, max_disp_len):
    if (find_request.get("query_type") != "find_cnf"
            or not any((sample["shard"], sample["pointer"]) == tuple(pair)
                       for pair in frame["pointers"])
            or type(max_disp_len) is not int or not 1 <= max_disp_len <= 10000):
        raise ValueError("Pointer or context window is outside its query frame.")
    return {"index": find_request["index"], "query": find_request["query"],
            "query_type": "get_doc_by_ptr", "s": sample["shard"],
            "ptr": sample["pointer"], "max_disp_len": max_disp_len}


def normalize_pointer(request, response, frame):
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("Invalid pointer response.")
    if response.get("token_ids") != frame["query_token_ids"]:
        raise ValueError("Pointer endpoint query-token echo changed.")
    doc = normalize_response(
        {**request, "query_type": "search_docs"},
        {"cnt": 1, "documents": [response]})["documents"][0]
    # The endpoint returns query IDs under this misleading field name.
    doc.pop("token_ids")
    doc.update(query_token_ids=frame["query_token_ids"], document_token_ids=None,
               shard=request["s"], pointer=request["ptr"],
               requested_window_tokens=request["max_disp_len"])
    if doc["availability"] == "retrieved":
        index, total, length, offset = (
            response.get(k) for k in ("doc_ix", "doc_len", "disp_len", "needle_offset"))
        if (any(type(x) is not int for x in (index, total, length, offset))
                or index < 0 or not 0 < length <= min(total, request["max_disp_len"])
                or not 0 <= offset < length):
            raise ValueError("Invalid pointer-window identity or dimensions.")
        marks = {span[1] for span in doc["spans"]}
        if not marks.intersection({"0", "1"}):
            raise ValueError("Accessible pointer context has no highlighted query clause.")
        doc.update(full_document=length == total,
                   highlighted_clauses=sorted(marks.intersection({"0", "1"})))
    return doc


def compare_windows(narrow, wide):
    identity = ("index", "shard", "pointer", "doc_ix")
    if any(narrow[k] != wide[k] for k in identity):
        raise ValueError("Context windows do not refer to the same pointer/document.")
    if narrow["availability"] != "retrieved" or wide["availability"] != "retrieved":
        return {"status": "unavailable_pair", "nested": None}
    if narrow["doc_len"] != wide["doc_len"]:
        raise ValueError("Document length changed between context windows.")
    offset = wide["needle_offset"] - narrow["needle_offset"]
    dimensions_nested = 0 <= offset and offset + narrow["disp_len"] <= wide["disp_len"]
    text_nested = narrow["text"] in wide["text"]
    return {"status": "verified_nested" if dimensions_nested and text_nested
            else "nesting_not_verified",
            "nested": dimensions_nested and text_nested,
            "dimensions_nested": dimensions_nested, "text_nested": text_nested,
            "same_text": narrow["text"] == wide["text"],
            "wide_full_document": wide["full_document"]}


class CnfCache(CorpusCache):
    """Immutable raw CNF responses sharing the existing durable request budget."""

    def query_cnf_api(self, request, *, transport=None):
        if (request.get("index") not in INDEXES
                or request.get("query_type") not in ("find_cnf", "get_doc_by_ptr")):
            raise ValueError("Unverified CNF request.")
        key = digest({"endpoint": ENDPOINT, "request": request, "sample": 0})
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / f"{key}.json"
            if path.exists():
                record = read_json(path)
                if (record["request"] != request or record["sample"] != 0
                        or digest(record["response"]) != record["response_sha256"]):
                    raise ValueError("Cached CNF response changed.")
                return record
            number = self._reserve_request()
            observed = datetime.now(timezone.utc).isoformat()
            try:
                if transport is None:
                    wire = urllib.request.Request(
                        ENDPOINT, data=json.dumps(request).encode(),
                        headers={"Content-Type": "application/json",
                                 "User-Agent": "corpus-evidence-research/0.1"})
                    with urllib.request.urlopen(wire, timeout=90) as connection:
                        raw = connection.read()
                else:
                    raw = transport(request)
                response = json.loads(raw)
                if not isinstance(response, dict) or response.get("error"):
                    raise ValueError(f"CNF API error: {response}")
                record = {
                    "endpoint": ENDPOINT, "request": request, "sample": 0,
                    "request_number": number, "observed_at": observed, "http_status": 200,
                    "response": response, "response_sha256": digest(response),
                    "wire_sha256": hashlib.sha256(raw).hexdigest(),
                }
                atomic_json(path, record)
                return record
            except BaseException as error:
                atomic_json(self.root / f"{key}.attempt-{number}.json", {
                    "request": request, "request_number": number, "observed_at": observed,
                    "error": f"{type(error).__name__}: {error}",
                })
                raise
