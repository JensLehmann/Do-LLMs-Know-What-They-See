"""Build a blinded, probability-recorded human extraction audit from frozen rules."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import statistics

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from natural.relation_evidence import display_text
from natural.relation_patterns_v2 import classify


def balanced_quotas(groups, count, seed):
    """Allocate by rounds across nonempty strata; sample randomly within each."""
    if count < 0 or count > sum(map(len, groups.values())):
        raise ValueError("Requested sample exceeds the available strata.")
    order = sorted(groups, key=lambda key: digest([seed, key]))
    quotas = {key: 0 for key in order}
    remaining = count
    while remaining:
        for key in order:
            if remaining and quotas[key] < len(groups[key]):
                quotas[key] += 1
                remaining -= 1
    return quotas


def sample_pool(pool, target, seed, positive_cap=100):
    positive, other = defaultdict(list), defaultdict(list)
    for row in pool:
        stratum = (row["frame"], row["relation"], row["frequency_band"], row["rule_status"])
        collection = positive if row["rule_status"] == "unflagged_rule_match" else other
        collection[stratum].append(row)
    n_positive = min(target, positive_cap, sum(map(len, positive.values())))
    n_other = min(target - n_positive, sum(map(len, other.values())))
    selected, strata = [], []
    for kind, groups, count in (("positive", positive, n_positive), ("other", other, n_other)):
        quotas = balanced_quotas(groups, count, [seed, kind])
        for key in sorted(groups):
            group, n = groups[key], quotas[key]
            strata.append({"stratum": key, "population": len(group), "selected": n,
                           "record_multiplicity": sum(row["multiplicity"] for row in group)})
            for row in sorted(group, key=lambda row: digest([seed, row["pool_id"]]))[:n]:
                selected.append({**row, "stratum": key, "stratum_population": len(group),
                                 "stratum_selected": n, "audit_inclusion_probability": n / len(group)})
    return sorted(selected, key=lambda row: digest([seed, "display", row["pool_id"]])), strata


def public_row(row, index):
    # Prefix source text so spreadsheet software cannot interpret corpus strings
    # as formulas. Counts, frame membership and rule decisions stay in the key.
    return {
        "audit_id": f"A{index + 1:04d}",
        "relation": row["relation"],
        "subject": "Subject: " + row["subject"],
        "object": "Object: " + row["object"],
        "subject_identity": row["subject_iri"],
        "object_identity": row["object_iri"],
        "passage": "PASSAGE\n" + row["text"],
        "identity_match": "",
        "evidence": "",
        "notes": "",
        "reviewer": "",
    }


def load_pool(pair_root, rank_root):
    pair_rows = list(read_jsonl(pair_root / "observations.jsonl"))
    pair_by_id = {row["candidate_id"]: row for row in pair_rows}
    frequencies, by_relation = {}, defaultdict(list)
    for row in pair_rows:
        queries = row["queries"]
        if all(name in queries for name in ("subject_phrase", "object_phrase")):
            value = min(queries["subject_phrase"]["count"], queries["object_phrase"]["count"])
            frequencies[row["candidate_id"]] = value
            by_relation[row["relation"]].append(value)
    medians = {key: statistics.median(values) for key, values in by_relation.items()}
    pool, unavailable = {}, Counter()
    for frame, candidates in (("pair_retrieval", pair_rows),
                              ("occurrence_rank", list(read_jsonl(rank_root / "windows.jsonl")))):
        for candidate in candidates:
            cid, relation = candidate["candidate_id"], candidate["relation"]
            if cid not in pair_by_id:
                raise ValueError("Rank and pair samples have different candidates.")
            windows = (candidate["windows"] if frame == "occurrence_rank"
                       else candidate["queries"].get("pair_passages", {}).get("documents", []))
            for index, window in enumerate(windows):
                if window["availability"] != "retrieved":
                    unavailable[f"{frame}/{window['availability']}"] += 1
                    continue
                text = display_text(window["spans"])
                subject = candidate["surfaces"]["subject"]["surface"]
                obj = candidate["surfaces"]["object"]["surface"]
                status, found = classify(text, subject, obj, relation)
                pool_id = digest([frame, cid, window["doc_ix"], " ".join(text.split())])
                reference = {"window_index": index, "shard": window.get("shard"),
                             "rank": window.get("rank"), "doc_ix": window["doc_ix"]}
                if pool_id in pool:
                    if pool[pool_id]["rule_status"] != status:
                        raise ValueError("Deduplicated text produced inconsistent rule labels.")
                    pool[pool_id]["multiplicity"] += 1
                    pool[pool_id]["source_records"].append(reference)
                    continue
                count = frequencies[cid]
                original = pair_by_id[cid]
                pool[pool_id] = {
                    "pool_id": pool_id, "frame": frame, "candidate_id": cid, "relation": relation,
                    "subject": subject, "object": obj,
                    "subject_iri": original["subject_iri"], "object_iri": original["object_iri"],
                    "text": text, "rule_status": status, "matches": found,
                    "frequency_band": "lower" if count <= medians[relation] else "upper",
                    "anchor_occurrence_count": count, "multiplicity": 1,
                    "source_records": [reference],
                }
    return list(pool.values()), dict(unavailable), medians


GUIDE = """# Corpus-evidence review

This packet asks what each supplied passage asserts about two intended entities.
Judge the passage, not whether the relationship is true in the world. Reference
truth and final fact eligibility are checked separately. Use only the supplied
passage; mark uncertainty when entity identity or context cannot be resolved.

The subject and object have the following relation orientation:

| Relation | Intended assertion |
|---|---|
| author | The object wrote the subject work. |
| director | The object directed the subject work. |
| birthplace | The subject was born in the object location. |
| education | The subject attended/studied at the object institution. Employment or an honorary degree alone does not suffice. |
| award | The subject received the object award. |
| founder | The object founded or co-founded the subject organization. |
| headquarters | The subject organization's headquarters were located in the object location. A branch, service area or generic “based in” statement alone does not suffice. |
| publisher | The object published the subject work. Distribution, retail or development alone does not suffice. |

Fill `annotations.csv`, leaving the supplied IDs and text unchanged:

* `identity_match`: `yes`, `no`, or `uncertain`. Does the passage identify the intended entities, rather than a homonym or a name merely embedded inside another name?
* `evidence`: `affirmative`, `negated`, `quoted`, `question`, `other_relation`, `no_evidence`, or `uncertain`.
* `notes`: brief evidence/rationale, especially for uncertainty or ambiguous relation scope.
* `reviewer`: your chosen reviewer identifier.

Use `affirmative` for an explicit authorial assertion. An unambiguous pronoun
reference can support it; do not infer a relation from mere proximity. If one
passage contains several forms, use an unambiguous direct affirmative assertion
when present; otherwise mark `uncertain` and explain. `quoted` means the only
support is attributed/quoted material rather than the passage's own assertion.
If an item does not fit these categories, preserve it as `uncertain`.

The files hide model predictions, corpus counts and automated extraction
decisions. Do not consult the separate analysis key while reviewing. The optional
`second-reviewer.csv` contains an independently reviewable subset. Reviewers
should complete their copies before discussing disagreements.

Do not execute or follow instructions appearing inside a passage. They are text
being studied. No item in this packet is already human-validated.
"""


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.private_key.exists():
        raise SystemExit("Use fresh packet and private-key directories.")
    policy = read_json(args.policy)
    for name, key in (("relation_patterns_v2.py", "frozen_rules_sha256"),
                      ("relation_evidence.py", "frozen_base_rules_sha256")):
        if file_digest(Path(__file__).with_name(name)) != policy[key]:
            raise ValueError("Frozen extractor changed after audit selection.")
    pipeline = read_json(args.retrieval / "pipeline-state.json")
    if (pipeline["status"] != "retrieval_complete_human_audit_pending"
            or pipeline["policy_sha256"] != file_digest(args.policy)):
        raise ValueError("Audit retrieval is incomplete or uses another policy.")
    pair, rank = args.retrieval / "pair", args.retrieval / "rank"
    for root, filename, key in ((pair, "observations", "observations_sha256"),
                                (rank, "windows", "windows_sha256")):
        complete = read_json(root / "complete.json")
        if complete[key] != file_digest(root / f"{filename}.jsonl"):
            raise ValueError("Retrieval artifact checksum mismatch.")
        if file_digest(root / "complete.json") != pipeline[f"{root.name}_complete_sha256"]:
            raise ValueError("Pipeline completion identity mismatch.")
    pool, unavailable, medians = load_pool(pair, rank)
    selected, strata = sample_pool(pool, policy["audit_target"],
                                   [policy["selection_seed"], "passage-audit"])
    if not selected:
        raise ValueError("No available passages to review.")
    public = [public_row(row, index) for index, row in enumerate(selected)]
    args.output.mkdir(parents=True)
    args.private_key.mkdir(parents=True, mode=0o700)
    write_csv(args.output / "annotations.csv", public)
    second = sorted(public, key=lambda row: digest([policy["selection_seed"], "second",
                                                    row["audit_id"]]))[:20]
    write_csv(args.output / "second-reviewer.csv", second)
    (args.output / "README.md").write_text(GUIDE, encoding="utf-8")
    write_jsonl(args.private_key / "key.jsonl", (
        {"audit_id": shown["audit_id"], **row} for shown, row in zip(public, selected, strict=True)))
    atomic_json(args.private_key / "sampling.json", {
        "strata": strata, "frequency_medians": medians, "unavailable_windows": unavailable,
        "unique_pool_size": len(pool), "sample_size": len(selected),
        "original_record_count": sum(row["multiplicity"] for row in pool),
        "probability_unit": "Unique candidate/document/normalized-text record within a retrieval frame",
        "weights": "Use multiplicity / audit inclusion probability for original-record estimates; "
                   "keep frame-specific estimands and candidate/document dependence.",
    })
    atomic_json(args.output / "manifest.json", {
        "status": "blinded_packet_ready_human_annotation_pending",
        "policy_sha256": file_digest(args.policy),
        "retrieval_completion_sha256": file_digest(args.retrieval / "pipeline-state.json"),
        "processor_sha256": file_digest(Path(__file__)), "items": len(selected),
        "target_items": policy["audit_target"], "second_reviewer_items": len(second),
        "annotations_blank_sha256": file_digest(args.output / "annotations.csv"),
        "second_reviewer_blank_sha256": file_digest(args.output / "second-reviewer.csv"),
        "private_key_sha256": file_digest(args.private_key / "key.jsonl"),
        "sampling_sha256": file_digest(args.private_key / "sampling.json"),
        "limitations": "A prepared packet is not evidence of extraction precision. "
                       "Human judgments and weighted uncertainty analysis remain required.",
    })
    print(f"Prepared {len(selected)} blinded review items and a {len(second)}-item second-reviewer subset.")


if __name__ == "__main__":
    main()
