"""Extract selected navigation records from an already downloaded official dump."""

import argparse
import bz2
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl

PREFIX = re.compile(rb'^\s*\{\s*"type"\s*:\s*"(?:item|property)"\s*,\s*"id"\s*:\s*"([QP][1-9][0-9]*)"')
MAX_LINE = 32 * 1024 * 1024


class HashingReader(io.RawIOBase):
    def __init__(self, raw):
        self.raw = raw
        self.sha256 = hashlib.sha256()
        self.bytes = 0

    def readable(self):
        return True

    def seekable(self):
        return False

    def read(self, size=-1):
        data = self.raw.read(size)
        self.sha256.update(data)
        self.bytes += len(data)
        return data


def extract(source, item_ids, output, *, source_sha256, source_bytes, snapshot_date,
            maximum_seconds, progress=None):
    source, output = Path(source), Path(output)
    wanted = set(item_ids)
    if (not wanted or len(wanted) != len(item_ids)
            or any(not re.fullmatch(r"Q[1-9][0-9]*", item) for item in wanted)
            or maximum_seconds <= 0 or output.exists()):
        raise ValueError("Require unique requested items, a positive bound and a fresh output.")
    before = source.stat()
    if before.st_size != source_bytes:
        raise ValueError("The dump byte size differs from its verified source record.")
    output.mkdir(parents=True)
    started, last_update = time.monotonic(), 0.
    state = {
        "status": "scanning_verified_dump", "pid": os.getpid(), "wanted_items": len(wanted),
        "matched_items": 0, "entity_lines": 0, "fallback_parses": 0, "compressed_bytes_read": 0,
        "source_sha256": source_sha256, "snapshot_date": snapshot_date,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    records = {}

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["elapsed_seconds"] = time.monotonic() - started
        atomic_json(output / "state.json", state)
        if progress is not None:
            progress(dict(state))

    save()
    try:
        with source.open("rb") as raw, (output / "matched-entities.partial.jsonl").open("xb") as selected:
            reader = HashingReader(raw)
            with bz2.BZ2File(reader, "rb") as decoded:
                line_number = 0
                while True:
                    line = decoded.readline(MAX_LINE + 2)
                    if not line:
                        break
                    line_number += 1
                    if len(line) > MAX_LINE:
                        raise ValueError("A dump entity line exceeds the declared byte bound.")
                    value = line.strip()
                    if value in (b"", b"[", b"]"):
                        continue
                    state["entity_lines"] += 1
                    if value.endswith(b","):
                        value = value[:-1]
                    prefix = PREFIX.match(value)
                    entity = None
                    if prefix:
                        item = prefix.group(1).decode("ascii")
                    else:
                        # A different legal key order must not hide a requested item.
                        entity = json.loads(value)
                        item = entity.get("id")
                        state["fallback_parses"] += 1
                    if item in wanted:
                        entity = entity if entity is not None else json.loads(value)
                        if entity.get("id") != item or entity.get("type") != "item" or item in records:
                            raise ValueError("A requested dump item is inconsistent or repeated.")
                        links = entity.get("sitelinks", {})
                        if not isinstance(links, dict):
                            raise ValueError("Invalid sitelink object in a requested entity.")
                        link = links.get("enwiki")
                        if link is not None and (
                                not isinstance(link, dict) or link.get("site") != "enwiki"
                                or not isinstance(link.get("title"), str)):
                            raise ValueError("Invalid English-Wikipedia link in a requested entity.")
                        records[item] = {
                            "item_id": item, "snapshot_date": snapshot_date,
                            "status": "english_sitelink_recorded_in_snapshot" if link else
                                      "english_sitelink_not_recorded_in_snapshot",
                            "sitelink": link, "entity_sha256": digest(entity), "source_line": line_number,
                            "source_revision": entity.get("lastrevid"), "source_modified": entity.get("modified"),
                        }
                        selected.write(value + b"\n")
                        state["matched_items"] = len(records)
                    if time.monotonic() - last_update >= 30:
                        if time.monotonic() - started >= maximum_seconds:
                            raise TimeoutError("Dump navigation scan exceeded its fixed wall bound.")
                        state["compressed_bytes_read"] = reader.bytes
                        selected.flush()
                        save()
                        last_update = time.monotonic()
            selected.flush()
            os.fsync(selected.fileno())
            state["compressed_bytes_read"] = reader.bytes
            if reader.bytes != source_bytes or reader.sha256.hexdigest() != source_sha256:
                raise ValueError("The full compressed stream does not match the verified dump checksum.")
        after = source.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("The dump file changed during extraction.")
        for item in wanted - records.keys():
            records[item] = {
                "item_id": item, "snapshot_date": snapshot_date,
                "status": "item_not_observed_in_full_snapshot", "sitelink": None,
            }
        os.replace(output / "matched-entities.partial.jsonl", output / "matched-entities.jsonl")
        write_jsonl(output / "sitelinks.jsonl", (records[item] for item in item_ids))
        atomic_json(output / "complete.json", {
            "status": "dated_dump_navigation_complete_current_claim_validation_separate",
            "requested_items": len(item_ids), "matched_items": state["matched_items"],
            "source_sha256": source_sha256, "source_bytes": source_bytes, "snapshot_date": snapshot_date,
            "sitelinks_sha256": file_digest(output / "sitelinks.jsonl"),
            "matched_entities_sha256": file_digest(output / "matched-entities.jsonl"),
            "worker_sha256": file_digest(Path(__file__)),
            "scope": "Complete compressed-stream checksum and targeted entity extraction. "
                     "Non-target bodies use an ID-prefix fast path. Navigation evidence is dated "
                     "to this dump; it does not replace current claims or validate answers.",
        })
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="stopped_preserve_partial", error=repr(error))
        raise
    finally:
        save()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    if file_digest(Path(__file__)) != policy["processor_sha256"]:
        raise ValueError("The extraction source differs from its policy.")
    if file_digest(Path(policy["items"])) != policy["items_sha256"]:
        raise ValueError("The fixed requested item set changed.")
    items = [row["item_id"] for row in read_jsonl(Path(policy["items"]))]
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    extract(policy["dump"], items, policy["output"], source_sha256=policy["dump_sha256"],
            source_bytes=policy["dump_bytes"], snapshot_date=policy["snapshot_date"],
            maximum_seconds=policy["maximum_seconds"])


if __name__ == "__main__":
    main()
