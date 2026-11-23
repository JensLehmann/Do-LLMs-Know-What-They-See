"""Inventory candidate aliases and ambiguity from the pinned Wikidata5M frame.

An alias in this archive is a candidate surface, not an entity-equivalence
judgment, an English-language guarantee, or a reference-time canonical name.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import tarfile
import unicodedata

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl

ENTITY_FILE = "wikidata5m_entity.txt"
RELATION_FILE = "wikidata5m_relation.txt"
NORMALIZATION = "nfc-whitespace-casefold-risk-key-v1"
MAXIMUM_LINE_BYTES = 16 * 1024 * 1024


def risk_key(text):
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def entity_rows(archive_path, *, maximum_rows):
    members, count = set(), 0
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            if (not member.isfile() or member.name not in {ENTITY_FILE, RELATION_FILE}
                    or member.name in members or member.size > 600_000_000):
                raise ValueError("Unexpected alias-archive member or size.")
            members.add(member.name)
            if member.name != ENTITY_FILE:
                continue
            stream = archive.extractfile(member)
            while raw := stream.readline(MAXIMUM_LINE_BYTES):
                if len(raw) >= MAXIMUM_LINE_BYTES:
                    raise ValueError("Alias row exceeds the bounded line size.")
                parts = raw.rstrip(b"\r\n").decode("utf-8").split("\t")
                if not re.fullmatch(r"Q[1-9][0-9]*", parts[0]) or len(parts) < 2:
                    raise ValueError("Malformed entity alias row.")
                count += 1
                if count > maximum_rows:
                    raise ValueError("Entity-row limit exceeded.")
                yield parts[0], list(dict.fromkeys(parts[1:]))
    if members != {ENTITY_FILE, RELATION_FILE}:
        raise ValueError("Alias archive lacks an expected member.")


def inventory(archive_path, candidates, *, maximum_rows=6_000_000, maximum_examples=20):
    if not candidates or maximum_examples < 1:
        raise ValueError("A candidate frame and positive example limit are required.")
    wanted = {value for row in candidates
              for value in (row["subject_id"], row["object_id"], *row["source_objects"])}
    if any(not re.fullmatch(r"Q[1-9][0-9]*", value) for value in wanted):
        raise ValueError("Candidate contains a non-item identifier.")
    found, seen = {}, set()
    largest = {"item_id": None, "distinct_alias_fields": 0}
    for item, aliases in entity_rows(archive_path, maximum_rows=maximum_rows):
        if item in seen:
            raise ValueError("Repeated entity ID prevents valid global collision counts.")
        seen.add(item)
        if len(aliases) > largest["distinct_alias_fields"]:
            largest = {"item_id": item, "distinct_alias_fields": len(aliases)}
        if item in wanted:
            found[item] = aliases
    population = len(seen)
    del seen
    within_frame = defaultdict(set)
    for item, aliases in found.items():
        for key in {risk_key(alias) for alias in aliases} - {""}:
            within_frame[key].add(item)
    counts, examples = Counter(), defaultdict(list)
    for item, aliases in entity_rows(archive_path, maximum_rows=maximum_rows):
        for key in {risk_key(alias) for alias in aliases} & within_frame.keys():
            counts[key] += 1
            if len(examples[key]) < maximum_examples:
                examples[key].append(item)
    entities = [
        {"item_id": item, "status": "candidate_aliases_require_semantic_validation",
         "source_aliases": aliases, "risk_keys": sorted({risk_key(x) for x in aliases} - {""}),
         "empty_alias_fields": sum(not alias.strip() for alias in aliases)}
        for item, aliases in sorted(found.items())]
    surfaces = [
        {"risk_key": key, "candidate_item_ids": sorted(ids),
         "global_item_count": counts[key], "global_item_examples": examples[key],
         "examples_truncated": counts[key] > len(examples[key])}
        for key, ids in sorted(within_frame.items())]
    report = {
        "status": "alias_risk_inventory_only", "archive_entities": population,
        "maximum_aliases_per_entity": largest,
        "requested_candidate_entities": len(wanted), "found_candidate_entities": len(found),
        "missing_candidate_entities": sorted(wanted - found.keys()),
        "candidate_entities_without_usable_aliases": sorted(
            item for item, aliases in found.items() if not any(alias.strip() for alias in aliases)),
        "candidate_empty_alias_fields": sum(not alias.strip() for aliases in found.values() for alias in aliases),
        "candidate_risk_keys": len(within_frame),
        "keys_shared_by_candidate_entities": sum(len(ids) > 1 for ids in within_frame.values()),
        "keys_shared_globally": sum(counts[key] > 1 for key in within_frame),
        "normalization": NORMALIZATION,
        "limitations": [
            "Aliases come from the old sampling frame; they are not validated at the later reference date.",
            "The archive has no per-alias language tag; the first alias is not certified canonical.",
            "Case-folded keys flag potential ambiguity, not semantic equivalence or a corpus-query policy.",
            "Global collision counts cover the archive only, not every real-world entity.",
            "No entity merge, exclusion, split assignment or frequency measurement is performed.",
        ],
    }
    return entities, surfaces, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "source_manifest", "candidates", "policy", "output"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    policy, source = read_json(args.policy), read_json(args.source_manifest)
    if (file_digest(args.archive) != source["sha256"]
            or source["sha256"] != policy["archive_sha256"]
            or file_digest(args.candidates) != policy["candidates_sha256"]
            or file_digest(Path(__file__)) != policy["processor_sha256"]
            or policy["normalization"] != NORMALIZATION
            or policy["maximum_line_bytes"] != MAXIMUM_LINE_BYTES):
        raise ValueError("Pinned source, candidate frame, processor or normalization differs.")
    if args.output.exists():
        raise ValueError("Use a fresh alias inventory directory.")
    entities, surfaces, report = inventory(
        args.archive, list(read_jsonl(args.candidates)),
        maximum_rows=policy["maximum_rows"], maximum_examples=policy["maximum_examples"])
    write_jsonl(args.output / "entities.jsonl", entities)
    write_jsonl(args.output / "surface-risks.jsonl", surfaces)
    atomic_json(args.output / "manifest.json", {
        **report, "source_manifest_sha256": file_digest(args.source_manifest),
        "policy_sha256": file_digest(args.policy),
        "entities_sha256": file_digest(args.output / "entities.jsonl"),
        "surface_risks_sha256": file_digest(args.output / "surface-risks.jsonl")})
    print(f"Inventoried {len(entities)} candidate entities and {len(surfaces)} candidate surface keys.")


if __name__ == "__main__":
    main()
