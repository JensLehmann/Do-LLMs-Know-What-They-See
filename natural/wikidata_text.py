"""Extract entity-linked Wikipedia context from a pinned Wikidata5M archive.

The archive supplies source context, not verified historical revisions,
entity equivalence, complete answer sets, or independently corroborated truth.
"""

import argparse
import gzip
import hashlib
from pathlib import Path
import re

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl


ITEM = re.compile(r"Q[1-9][0-9]*")


def wanted_entities(candidates):
    wanted = set()
    for row in candidates:
        wanted.update([row["subject_id"], row["object_id"], *row["source_objects"]])
    if not wanted or any(not isinstance(item, str) or not ITEM.fullmatch(item) for item in wanted):
        raise ValueError("Candidate entities must be canonical nonempty Wikidata item IDs.")
    return wanted


def extract_rows(stream, wanted, *, maximum_line_bytes=16 * 1024 * 1024):
    """Scan the whole binary TSV stream, retaining exact text for wanted IDs."""
    if not wanted or any(not ITEM.fullmatch(item) for item in wanted):
        raise ValueError("Expected a nonempty set of canonical Wikidata item IDs.")
    if type(maximum_line_bytes) is not int or maximum_line_bytes < 8:
        raise ValueError("Invalid source line bound.")
    found, rows = {}, 0
    while True:
        raw = stream.readline(maximum_line_bytes + 1)
        if not raw:
            break
        rows += 1
        if len(raw) > maximum_line_bytes:
            raise ValueError(f"Source row {rows} exceeds the recorded line bound.")
        content = raw[:-1] if raw.endswith(b"\n") else raw
        content = content[:-1] if content.endswith(b"\r") else content
        fields = content.split(b"\t", 1)
        if len(fields) != 2:
            raise ValueError(f"Malformed source row {rows}.")
        item = fields[0].decode("ascii")
        if not ITEM.fullmatch(item):
            raise ValueError(f"Invalid item identifier at source row {rows}.")
        if item not in wanted:
            continue
        if item in found:
            raise ValueError(f"Duplicate source text record for {item}.")
        text = fields[1].decode("utf-8")
        if not text.strip():
            raise ValueError(f"Empty text for requested item {item}.")
        found[item] = {
            "item_id": item, "status": "source_text_available_unvalidated",
            "source_line": rows, "source_line_sha256": hashlib.sha256(raw).hexdigest(),
            "text": text, "text_sha256": digest(text),
            "historical_revision_verified": False,
            "snapshot_timestamp": None,
        }
    return found, {"source_rows_scanned": rows, "requested_entities": len(wanted),
                   "found_entities": len(found), "missing_entities": sorted(wanted - found.keys())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "candidates", "source-provenance", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh output directory; preserve previous source inventories.")
    source = read_json(args.source_provenance)
    candidates = read_json(args.candidates / "manifest.json")
    path = args.candidates / "candidates.jsonl"
    if (source["status"] != "download_verified"
            or args.archive.stat().st_size != source["bytes"]
            or file_digest(args.archive) != source["sha256"]
            or file_digest(path) != candidates["candidates_sha256"]):
        raise SystemExit("Pinned archive or candidate checksum differs.")
    wanted = wanted_entities(read_jsonl(path))
    with gzip.open(args.archive, "rb") as stream:
        found, summary = extract_rows(stream, wanted)
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "entities.jsonl", (found[item] for item in sorted(found)))
    atomic_json(args.output / "manifest.json", {
        "status": "source_text_inventory_complete_semantic_and_temporal_validation_pending",
        "source_provenance_sha256": file_digest(args.source_provenance),
        "archive_sha256": source["sha256"],
        "candidate_manifest_sha256": file_digest(args.candidates / "manifest.json"),
        "candidate_rows_sha256": file_digest(path), "processor_sha256": file_digest(Path(__file__)),
        "entities_sha256": file_digest(args.output / "entities.jsonl"),
        "maximum_line_bytes": 16 * 1024 * 1024, **summary,
        "interpretation": [
            "Wikidata item-to-text links are supplied by the dataset and remain unvalidated.",
            "Text may share Wikipedia provenance with KG claims; it is not independent world truth.",
            "Individual article revisions and temporal eligibility are not established by this archive.",
            "Missing text remains missing context and is not a false-claim or exclusion label.",
            "Source answer completeness and canonical/alias identity require separate validation.",
        ],
    })
    print(f"Extracted {len(found)} of {len(wanted)} requested entity contexts; no facts certified.")


if __name__ == "__main__":
    main()
