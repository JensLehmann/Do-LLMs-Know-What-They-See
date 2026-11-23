"""Execute a pinned corpus-query plan without assigning semantic exposure labels."""

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
from pathlib import Path
import time
import urllib.error

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.corpus import CorpusCache
from natural.corpus_sample import summarize


def load_plan(folder, manifest_sha256):
    if file_digest(folder / "complete.json") != manifest_sha256:
        raise ValueError("Query-plan completion identity differs.")
    manifest = read_json(folder / "complete.json")
    if (manifest["status"] != "queries_prepared_not_executed"
            or file_digest(folder / "plans.jsonl") != manifest["plans_sha256"]
            or file_digest(folder / "requests.jsonl") != manifest["requests_sha256"]):
        raise ValueError("Query-plan files differ.")
    plans = list(read_jsonl(folder / "plans.jsonl"))
    requests = list(read_jsonl(folder / "requests.jsonl"))
    if (len({row["candidate_id"] for row in plans}) != len(plans)
            or len(plans) != manifest["candidates"]
            or len(requests) != manifest["distinct_requests"]):
        raise ValueError("Query plan contains repeated candidates or incorrect totals.")
    intended = {digest(request): request for row in plans for request in row["requests"].values()}
    observed = {}
    for row in requests:
        key = row["request_sha256"]
        if key != digest(row["request"]) or key in observed:
            raise ValueError("Duplicate or mismatched request identity.")
        observed[key] = row["request"]
    if observed != intended:
        raise ValueError("Request inventory differs from the candidate plans.")
    return plans, requests


class PacedCache(CorpusCache):
    """Apply per-execution limits only to uncached network attempts."""

    def __init__(self, root, policy, progress, *, monotonic=time.monotonic, sleep=time.sleep):
        super().__init__(root, budget=policy["shared_cache_request_budget"],
                         prior_requests=policy["prior_diagnostic_requests"])
        self.policy = policy
        self.progress = progress
        self.monotonic = monotonic
        self.sleep = sleep
        self.deadline = monotonic() + policy["maximum_wall_seconds"]
        self.last_request = None
        self.new_requests = 0

    def _reserve_request(self):
        if self.new_requests >= self.policy["maximum_new_requests"]:
            raise RuntimeError("Execution request limit reached; cached successes remain available.")
        delay = 0 if self.last_request is None else max(
            0, self.policy["minimum_request_interval_seconds"] -
            (self.monotonic() - self.last_request))
        if self.monotonic() + delay + 95 >= self.deadline:
            raise TimeoutError("No new corpus request fits within the remaining wall budget.")
        if delay:
            self.sleep(delay)
        number = super()._reserve_request()
        self.new_requests += 1
        self.last_request = self.monotonic()
        self.progress(self.new_requests, number)
        return number

    def query(self, request, *, sample=0, retries=0, transport=None):
        """Optional bounded throttle recovery; every attempt reserves budget.

        Default zero preserves earlier frozen executions. Backpressure waits
        are never shortened, and other errors remain terminal.
        """
        if retries != 0:
            raise ValueError("Use the explicitly bounded throttle policy, not nested retries.")
        limit = self.policy.get("throttle_retries", 0)
        if type(limit) is not int or not 0 <= limit <= 2:
            raise ValueError("At most two throttle retries are supported.")
        for attempt in range(limit + 1):
            try:
                return super().query(request, sample=sample, retries=0, transport=transport)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 503) or attempt == limit:
                    raise
                delay = 300.
                value = error.headers.get("Retry-After") if error.headers else None
                if value:
                    try:
                        try:
                            requested = float(value)
                        except ValueError:
                            requested = parsedate_to_datetime(value).timestamp() - time.time()
                        delay = max(delay, requested)
                    except (ValueError, TypeError, OverflowError):
                        pass
                if self.monotonic() + delay + 95 >= self.deadline:
                    raise TimeoutError("Server backpressure does not fit the remaining execution window.") from error
                self.sleep(delay)


def execute(plan, policy_path, cache, output, *, transport=None,
            monotonic=time.monotonic, sleep=time.sleep):
    policy = read_json(policy_path)
    if file_digest(Path(__file__)) != policy["processor_sha256"]:
        raise ValueError("Corpus executor differs from the pinned source.")
    if set(policy["dependency_sha256"]) != {"corpus.py", "corpus_sample.py"}:
        raise ValueError("Pin the cache/normalizer and summary dependencies.")
    for name, expected in policy["dependency_sha256"].items():
        if file_digest(Path(__file__).with_name(name)) != expected:
            raise ValueError("Corpus dependency changed: " + name)
    plans, requests = load_plan(plan, policy["plan_manifest_sha256"])
    if (not plans or policy["minimum_request_interval_seconds"] < 5
            or not 120 <= policy["maximum_wall_seconds"] <= 86400
            or not 0 <= policy["maximum_new_requests"] <= len(requests)
            or policy["shared_cache_request_budget"] <= 0
            or policy["shared_cache_request_budget"] < policy["maximum_new_requests"]
            or not 0 <= policy["prior_diagnostic_requests"] <= policy["shared_cache_request_budget"]):
        raise ValueError("Invalid corpus execution envelope.")
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "policy.json", policy)
    started = monotonic()
    state = {
        "status": "starting", "pid": os.getpid(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": file_digest(policy_path), "total_queries": len(requests),
        "completed_queries": 0, "new_requests": 0, "completed_candidates": 0,
    }

    def save():
        state.update(updated_at=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=monotonic() - started)
        atomic_json(output / "state.json", state)

    def progress(count, number):
        state.update(new_requests=count, latest_shared_request_number=number)
        save()

    client = PacedCache(cache, policy, progress, monotonic=monotonic, sleep=sleep)
    results, rows = {}, []
    save()
    try:
        for row in requests:
            if monotonic() >= client.deadline:
                raise TimeoutError("Execution wall limit reached.")
            key, request = row["request_sha256"], row["request"]
            state.update(status="retrieving", current_request_sha256=key)
            save()
            record, normalized = client.query(request, retries=0, transport=transport)
            result = {
                **normalized, "request": request, "request_number": record["request_number"],
                "observed_at": record["observed_at"], "response_sha256": record["response_sha256"],
                "request_sha256": key,
            }
            atomic_json(output / "queries" / (key + ".json"), result)
            results[key] = result
            state["completed_queries"] += 1
            save()
        for row in plans:
            observation = {
                "candidate_id": row["candidate_id"], "relation": row["relation"],
                "subject_iri": "http://www.wikidata.org/entity/" + row["subject_id"],
                "object_iri": "http://www.wikidata.org/entity/" + row["object_id"],
                "surfaces": row["surfaces"], "statement_status": row["statement_status"],
                "candidate_plan_sha256": digest(row),
                "queries": {name: results[digest(request)] for name, request in row["requests"].items()},
                "status": "corpus_retrieved_semantic_validation_pending",
            }
            rows.append(observation)
        write_jsonl(output / "observations.jsonl", rows)
        atomic_json(output / "complete.json", {
            "status": "corpus_queries_complete_semantic_validation_pending",
            "policy_sha256": file_digest(policy_path),
            "plan_manifest_sha256": policy["plan_manifest_sha256"],
            "observations_sha256": file_digest(output / "observations.jsonl"),
            "candidates": len(rows), "distinct_queries": len(requests),
            "new_requests": client.new_requests, "summary": summarize(rows),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "interpretation": "Literal corpus counts and retrieved passages; missing surfaces "
            "remain absent queries. No entity identity, claim validity or semantic exposure "
            "label is inferred. Cached responses retain their original acquisition times.",
        })
        state.update(status="complete", completed_candidates=len(rows))
        save()
    except BaseException as error:
        state.update(status="stopped_requires_review", error=f"{type(error).__name__}: {error}")
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "policy", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    execute(args.plan, args.policy, args.cache, args.output)


if __name__ == "__main__":
    main()
