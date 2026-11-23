"""Validate completed human-audit CSVs without changing their blinded packet.

This joins recorded annotations to the private sampling key. It does not
adjudicate disagreements, impute missing labels, estimate precision, or certify
that the extraction gate passed.
"""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from natural.evidence_audit import public_row

ANNOTATION_FIELDS = ("identity_match", "evidence", "notes", "reviewer")
IDENTITY = {"yes", "no", "uncertain"}
EVIDENCE = {"affirmative", "negated", "quoted", "question",
            "other_relation", "no_evidence", "uncertain"}


def outcome(identity, evidence, reviewer):
    if identity and identity not in IDENTITY:
        raise ValueError(f"Unsupported identity label: {identity}")
    if evidence and evidence not in EVIDENCE:
        raise ValueError(f"Unsupported evidence label: {evidence}")
    if not identity or not evidence or not reviewer:
        return "incomplete"
    if identity == "no":
        return "negative"
    if identity == "uncertain" or evidence == "uncertain":
        return "unresolved"
    return "affirmative" if evidence == "affirmative" else "negative"


def join_annotations(keys, rows):
    by_id = {row["audit_id"]: row for row in keys}
    if len(by_id) != len(keys):
        raise ValueError("Duplicate audit IDs in the private key.")
    annotations = {}
    for row in rows:
        aid = row.get("audit_id")
        if aid not in by_id or aid in annotations:
            raise ValueError(f"Unknown or duplicate annotation ID: {aid}")
        expected = public_row(by_id[aid], 0)
        expected["audit_id"] = aid
        if set(row) != set(expected) or any(value is None for value in row.values()):
            raise ValueError("CSV columns are missing, extra, duplicated or malformed.")
        if any(row[key] != value for key, value in expected.items()
               if key not in ANNOTATION_FIELDS):
            raise ValueError(f"Supplied evidence/identity metadata was edited for {aid}.")
        values = {key: row[key].strip() for key in ANNOTATION_FIELDS}
        values["outcome"] = outcome(
            values["identity_match"], values["evidence"], values["reviewer"])
        annotations[aid] = values
    joined = []
    for key in keys:
        aid = key["audit_id"]
        pi = key["audit_inclusion_probability"]
        selected, population = key["stratum_selected"], key["stratum_population"]
        multiplicity = key["multiplicity"]
        if (not 0 < pi <= 1 or not 0 < selected <= population
                or not math.isclose(pi, selected / population, rel_tol=1e-12)
                or not isinstance(multiplicity, int) or multiplicity < 1):
            raise ValueError(f"Invalid sampling probability or multiplicity for {aid}.")
        annotation = annotations.get(aid, {
            **dict.fromkeys(ANNOTATION_FIELDS, ""), "outcome": "incomplete"})
        joined.append({
            **key, "annotation": annotation, "annotation_row_present": aid in annotations,
            "audit_weight_unique_records": 1 / pi,
            "audit_weight_original_records": multiplicity / pi,
        })
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "private-key", "annotations", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_json(args.packet / "manifest.json")
    if manifest["status"] != "blinded_packet_ready_human_annotation_pending":
        raise ValueError("Expected a frozen blinded audit packet.")
    for path, field in ((args.private_key / "key.jsonl", "private_key_sha256"),
                        (args.private_key / "sampling.json", "sampling_sha256")):
        if file_digest(path) != manifest[field]:
            raise ValueError("Private sampling key changed after packet preparation.")
    keys = list(read_jsonl(args.private_key / "key.jsonl"))
    sampling = read_json(args.private_key / "sampling.json")
    if len(keys) != manifest["items"] or len(keys) != sampling["sample_size"]:
        raise ValueError("Packet and sampling-key sizes disagree.")
    with args.annotations.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicated CSV header.")
        rows = list(reader)
    joined = join_annotations(keys, rows)
    if args.output.exists():
        raise ValueError("Preserve existing ingestion outputs; use a fresh directory.")
    args.output.mkdir(parents=True, mode=0o700)
    write_jsonl(args.output / "joined.jsonl", joined)
    totals = Counter(row["annotation"]["outcome"] for row in joined)
    groups = {}
    for row in joined:
        group = (row["frame"], row["rule_status"])
        groups.setdefault(group, Counter())[row["annotation"]["outcome"]] += 1
    report = {
        "status": "annotations_incomplete" if totals["incomplete"]
                  else "annotations_recorded_weighted_analysis_pending",
        "packet_manifest_sha256": file_digest(args.packet / "manifest.json"),
        "annotations_sha256": file_digest(args.annotations),
        "private_key_sha256": manifest["private_key_sha256"],
        "sampling_sha256": manifest["sampling_sha256"],
        "processor_sha256": file_digest(Path(__file__)),
        "joined_sha256": file_digest(args.output / "joined.jsonl"),
        "counts": dict(totals),
        "missing_annotation_ids": [r["audit_id"] for r in joined if not r["annotation_row_present"]],
        "counts_by_frame_and_rule": [
            {"frame": frame, "rule_status": rule, "counts": dict(counts)}
            for (frame, rule), counts in sorted(groups.items())],
        "unsampled_strata": [row for row in sampling["strata"] if row["selected"] == 0],
        "limitations": [
            "Ingestion validates file identity and label syntax, not annotation correctness or authorship.",
            "Incomplete and unresolved judgments remain separate; neither is imputed as negative evidence.",
            "Weights correct only audit subsampling within its recorded retrieval frame, not corpus-wide selection.",
            "Precision, missed-evidence sensitivity, clustered uncertainty and reviewer agreement still require analysis.",
            "A recorded affirmative passage judgment is not independent world-truth validation.",
        ],
    }
    atomic_json(args.output / "report.json", report)
    print(report["status"], dict(totals), flush=True)


if __name__ == "__main__":
    main()
