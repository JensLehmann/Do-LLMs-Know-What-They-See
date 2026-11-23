"""Reproducible sampling of phrase-occurrence ranks from the public index.

Ranks sample occurrences, not unique documents. The public rank endpoint
overwrites document token IDs with query token IDs; do not infer token offsets
in returned text from that field.
"""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import random
import urllib.request

from exposurelab.io import atomic_json, digest, read_json
from natural.corpus import CorpusCache, ENDPOINT, INDEXES, make_request, normalize_response


def find_request(index, phrase):
    return {**make_request(index, [phrase]), "query_type": "find"}


def normalize_find(response):
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("Invalid occurrence-frame response.")
    count, segments = response.get("cnt"), response.get("segment_by_shard")
    if type(count) is not int or count < 0 or not isinstance(segments, list) or not segments:
        raise ValueError("Missing occurrence count or shard ranges.")
    for segment in segments:
        if (not isinstance(segment, list) or len(segment) != 2
                or any(type(x) is not int for x in segment)
                or not 0 <= segment[0] <= segment[1]):
            raise ValueError("Invalid suffix-array range.")
    if sum(b - a for a, b in segments) != count:
        raise ValueError("Shard ranges do not cover the declared occurrence count.")
    ids = response.get("token_ids")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Missing query token identity.")
    return {"count": count, "segments": segments, "query_token_ids": ids}


def sample_ranks(frame, n, seed):
    if type(n) is not int or n < 1:
        raise ValueError("Sample size must be positive.")
    total = frame["count"]
    n = min(n, total)
    # A global ordinal makes each occurrence equally likely even when shard
    # sizes differ by many orders of magnitude. range does not materialize N.
    selected = random.Random(seed).sample(range(total), n)
    output = []
    for order, ordinal in enumerate(selected):
        residual = ordinal
        for shard, (start, end) in enumerate(frame["segments"]):
            length = end - start
            if residual < length:
                output.append({
                    "sample_order": order, "global_ordinal": ordinal, "shard": shard,
                    "rank": start + residual, "population_occurrences": total,
                    "sample_size": n, "inclusion_probability": n / total,
                })
                break
            residual -= length
        else:
            raise ValueError("Ordinal lies outside the verified occurrence frame.")
    return output


def rank_request(index, phrase, frame, sample, max_disp_len):
    request = find_request(index, phrase)
    shard, rank = sample["shard"], sample["rank"]
    if (type(shard) is not int or not 0 <= shard < len(frame["segments"])
            or type(rank) is not int
            or not frame["segments"][shard][0] <= rank < frame["segments"][shard][1]
            or type(max_disp_len) is not int or not 1 <= max_disp_len <= 10000):
        raise ValueError("Rank or window is outside the documented frame.")
    return {**request, "query_type": "get_doc_by_rank", "s": shard,
            "rank": rank, "max_disp_len": max_disp_len}


def normalize_rank(request, response, frame):
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError("Invalid ranked document response.")
    if response.get("token_ids") != frame["query_token_ids"]:
        raise ValueError("Rank endpoint query-token echo changed; inspect the response schema.")
    result = normalize_response(
        {**request, "query_type": "search_docs"},
        {"cnt": 1, "documents": [response]})["documents"][0]
    # This is not the returned passage's token sequence. Keep this distinction
    # explicit even though the wire response names it token_ids.
    result.pop("token_ids")
    result.update(query_token_ids=frame["query_token_ids"], document_token_ids=None,
                  text_representation="Concatenated independently decoded API spans; raw spans retained")
    if result["availability"] == "retrieved":
        doc_len, length, offset = (response.get(key) for key in ("doc_len", "disp_len", "needle_offset"))
        if (any(type(x) is not int for x in (doc_len, length, offset))
                or not 0 < length <= min(doc_len, request["max_disp_len"])
                or not 0 <= offset < length):
            raise ValueError("Invalid occurrence-window dimensions.")
        if not any(span[1] == "0" for span in result["spans"]):
            raise ValueError("Accessible ranked window contains no highlighted query occurrence.")
    return result


class RankCache(CorpusCache):
    """Shares the durable request budget; halts on errors without retries."""

    def query_rank_api(self, request, *, transport=None):
        if request.get("index") not in INDEXES or request.get("query_type") not in (
                "find", "get_doc_by_rank"):
            raise ValueError("Unverified rank request.")
        key = digest({"endpoint": ENDPOINT, "request": request, "sample": 0})
        with (self.root / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / f"{key}.json"
            if path.exists():
                saved = read_json(path)
                if (saved["request"] != request or saved["sample"] != 0
                        or digest(saved["response"]) != saved["response_sha256"]):
                    raise ValueError("Cached ranked response changed.")
                return saved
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
                    raise ValueError(f"Rank API error: {response}")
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
