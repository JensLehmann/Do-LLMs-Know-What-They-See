"""Retrieve prespecified occurrence windows for the DBpedia feasibility panel."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.rank_corpus import (RankCache, find_request, normalize_find, normalize_rank,
                                rank_request, sample_ranks)


def choose_anchor(frames):
    return min(("subject", "object"), key=lambda role: (
        frames[role]["count"], role != "subject"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-feasibility", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    source = args.corpus_feasibility / "observations.jsonl"
    complete = read_json(args.corpus_feasibility / "complete.json")
    if (complete["status"] != "retrieval_feasibility_complete_no_semantic_labels"
            or file_digest(source) != complete["observations_sha256"]
            or complete["observations_sha256"] != policy["source_observations_sha256"]):
        raise ValueError("Source observations are incomplete or changed.")
    rows = list(read_jsonl(source))
    if len(rows) * (2 + policy["sample_size_per_candidate"]) > policy["maximum_uncached_queries"]:
        raise ValueError("Sample exceeds the recorded request envelope.")
    identity = {
        "policy_sha256": file_digest(args.policy), "source_observations_sha256": file_digest(source),
        "processor_sha256": file_digest(Path(__file__)),
        "client_sha256": file_digest(Path(__file__).with_name("rank_corpus.py")),
        "shared_client_sha256": file_digest(Path(__file__).with_name("corpus.py")),
    }
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.output / "identity.json").exists() and read_json(args.output / "identity.json") != identity:
        raise ValueError("Existing rank sample has different provenance.")
    atomic_json(args.output / "identity.json", identity)
    if (args.output / "complete.json").exists():
        prior = read_json(args.output / "complete.json")
        if prior["windows_sha256"] != file_digest(args.output / "windows.jsonl"):
            raise ValueError("Completed rank observations changed.")
        print("Existing rank sample is complete and verified.")
        return
    state = {"status": "retrieving_occurrence_windows", "pid": os.getpid(),
             "completed_candidates": 0, "total_candidates": len(rows),
             "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_json(args.output / "state.json", state)
    client = RankCache(args.cache, budget=policy["request_budget"])
    last_request = 0.0

    def query(request):
        nonlocal last_request
        time.sleep(max(0, policy["minimum_request_interval_seconds"] - (time.monotonic() - last_request)))
        record = client.query_rank_api(request)
        last_request = time.monotonic()
        return record

    output, summary = [], defaultdict(Counter)
    try:
        for row in rows:
            cid = row["candidate_id"]
            state["current_candidate"] = cid
            result = {key: row[key] for key in (
                "candidate_id", "relation", "subject_iri", "object_iri", "surfaces")}
            result["windows"] = []
            if any(row["surfaces"][role]["status"] != "available" for role in ("subject", "object")):
                result["status"] = "missing_surface_no_sampling"
            else:
                frames, records = {}, {}
                for role in ("subject", "object"):
                    phrase = row["surfaces"][role]["surface"]
                    request = find_request(policy["index"], phrase)
                    records[role] = query(request)
                    frames[role] = normalize_find(records[role]["response"])
                    if frames[role]["count"] != row["queries"][f"{role}_phrase"]["count"]:
                        raise ValueError(f"Exact phrase count changed for {cid}, {role}.")
                role = choose_anchor(frames)
                frame, phrase = frames[role], row["surfaces"][role]["surface"]
                seed = digest([policy["seed"], cid, policy["index"], phrase])
                ranks = sample_ranks(frame, policy["sample_size_per_candidate"], seed)
                plan = {
                    "candidate_id": cid, "anchor_role": role, "anchor_surface": phrase,
                    "seed": seed, "frame": frame, "sample": ranks,
                    "find_response_sha256": {r: x["response_sha256"] for r, x in records.items()},
                    "policy_sha256": identity["policy_sha256"],
                }
                plan_path = args.output / "plans" / f"{digest(cid)}.json"
                if plan_path.exists() and read_json(plan_path) != plan:
                    raise ValueError("An existing rank selection changed.")
                atomic_json(plan_path, plan)  # frozen before retrieving any window
                result.update(anchor_role=role, anchor_surface=phrase,
                              population_occurrences=frame["count"], sample_size=len(ranks),
                              plan_sha256=file_digest(plan_path))
                for sample in ranks:
                    request = rank_request(policy["index"], phrase, frame, sample, policy["max_disp_len"])
                    record = query(request)
                    window = normalize_rank(request, record["response"], frame)
                    result["windows"].append({
                        **sample, **window, "request": request,
                        "response_sha256": record["response_sha256"],
                        "request_number": record["request_number"],
                        "observed_at": record["observed_at"],
                        "semantic_annotation": None,
                    })
                result["status"] = ("sampled_occurrence_windows_unannotated" if ranks
                                    else "literal_anchor_undetected_no_fact_absence_claim")
            output.append(result)
            summary[row["relation"]][result["status"]] += 1
            for window in result["windows"]:
                summary[row["relation"]][f"windows_{window['availability']}"] += 1
            state.update(completed_candidates=len(output), updated_at=datetime.now(timezone.utc).isoformat())
            atomic_json(args.output / "state.json", state)
        write_jsonl(args.output / "windows.jsonl", output)
        atomic_json(args.output / "complete.json", {
            **identity, "status": "occurrence_feasibility_complete_unannotated",
            "windows_sha256": file_digest(args.output / "windows.jsonl"),
            "candidates": len(output), "by_relation": dict(summary),
            "interpretation": policy["interpretation"],
        })
        state.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
    except BaseException as error:
        state.update(status="stopped_with_error", error=f"{type(error).__name__}: {error}",
                     stopped_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)
        raise
    print(f"Completed occurrence-window sampling for {len(output)} candidates; annotations pending.")


if __name__ == "__main__":
    main()
