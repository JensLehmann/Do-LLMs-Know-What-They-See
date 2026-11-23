"""Read official Wikidata JSON dumps and sample a reproducible candidate frame.

The sample is uniform over eligible subject/property pairs within each relation,
with one independently selected nondeprecated item-valued object per pair.
It is not a uniform sample of triples or a certification of their truth.
All statement ranks, qualifiers, references and alternative objects are retained.
"""

from collections import Counter
import bz2
import hashlib
import heapq
import json
from pathlib import Path
import queue
import re
import sqlite3
import threading

from exposurelab.io import digest, write_jsonl

ITEM = re.compile(r"Q[1-9][0-9]*\Z")
PROPERTY = re.compile(r"P[1-9][0-9]*\Z")
MAXIMUM_LINE_BYTES = 32 * 1024 * 1024
LANGUAGES = ("en", "mul")


def prefetch_chunks(chunks, *, capacity=8):
    """Overlap bzip2's GIL-releasing decompression with parsing, in bounded RAM.

    Exceptions from the producer are propagated after already-produced chunks.
    Closing the consumer signals cancellation; the producer must not perform
    unbounded blocking I/O. A bounded queue prevents a fast decoder from filling
    memory while the consumer parses a large entity.
    """
    if capacity < 1:
        raise ValueError("A positive prefetch capacity is required.")
    pending, stop = queue.Queue(maxsize=capacity), threading.Event()

    def put(message):
        while not stop.is_set():
            try:
                pending.put(message, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def produce():
        try:
            for chunk in chunks:
                if not put(("data", chunk)):
                    return
        except BaseException as error:
            put(("error", error))
        else:
            put(("end", None))
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()

    worker = threading.Thread(target=produce, name="dump-decompression", daemon=True)
    worker.start()
    try:
        while True:
            kind, value = pending.get()
            if kind == "end":
                return
            if kind == "error":
                raise value
            yield value
    finally:
        stop.set()
        worker.join(timeout=1)


def decompress_chunks(chunks, *, maximum_output_bytes, block_bytes=1024 * 1024):
    """Decode concatenated bzip2 streams, rejecting truncation and excess output.

    ``chunks`` may wait for a growing file, but its exhaustion must mean actual
    end of input. Partial prefixes must never be represented as complete dumps.
    """
    if maximum_output_bytes < 1 or block_bytes < 1:
        raise ValueError("Positive decompression bounds are required.")
    decoder, total, streams = None, 0, 0
    for compressed in chunks:
        if not isinstance(compressed, bytes):
            raise TypeError("Compressed chunks must be bytes.")
        while compressed:
            if decoder is None:
                decoder = bz2.BZ2Decompressor()
            while True:
                decoded = decoder.decompress(compressed, max_length=block_bytes)
                compressed = b""
                total += len(decoded)
                if total > maximum_output_bytes:
                    raise ValueError("Dump exceeds the uncompressed byte limit.")
                if decoded:
                    yield decoded
                if decoder.eof:
                    compressed = decoder.unused_data
                    decoder = None
                    streams += 1
                    break
                if decoder.needs_input:
                    break
    if decoder is not None or streams == 0:
        raise ValueError("Incomplete or empty bzip2 input.")


def bounded_lines(chunks, *, maximum_line_bytes=MAXIMUM_LINE_BYTES):
    """Split bytes without buffering an unbounded entity record."""
    if maximum_line_bytes < 1:
        raise ValueError("A positive line limit is required.")
    pending = bytearray()
    for chunk in chunks:
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = len(chunk) if end < 0 else end + 1
            if len(pending) + stop - start > maximum_line_bytes:
                raise ValueError("An entity line exceeds its byte limit.")
            pending.extend(chunk[start:stop])
            if end >= 0:
                yield bytes(pending)
                pending.clear()
            start = stop
    if pending:
        yield bytes(pending)


def entity_records(chunks, *, maximum_line_bytes=MAXIMUM_LINE_BYTES):
    """Parse the official array format, with one complete entity per line.

    Yield entity JSON and the physical source line's identity. No sampling is
    finalized unless the consumer exhausts and validates the complete stream.
    """
    opened, closed, previous_comma, records = False, False, False, 0
    for line_number, raw in enumerate(
            bounded_lines(chunks, maximum_line_bytes=maximum_line_bytes), 1):
        line = raw.strip()
        if not line:
            continue
        if not opened:
            if line != b"[":
                raise ValueError("Expected the opening Wikidata array delimiter.")
            opened = True
            continue
        if closed:
            raise ValueError("Content follows the closing array delimiter.")
        if line == b"]":
            if records and previous_comma:
                raise ValueError("Trailing comma in the Wikidata array.")
            closed = True
            continue
        if records and not previous_comma:
            raise ValueError("Missing comma between entity records.")
        previous_comma = line.endswith(b",")
        entity = json.loads(line[:-1] if previous_comma else line)
        if not isinstance(entity, dict) or not isinstance(entity.get("id"), str):
            raise ValueError("Malformed entity record.")
        if entity.get("type") == "item" and not ITEM.fullmatch(entity["id"]):
            raise ValueError("Malformed item identifier.")
        records += 1
        yield entity, {
            "line_number": line_number,
            "line_sha256": hashlib.sha256(raw).hexdigest(),
        }
    if not opened or not closed:
        raise ValueError("Incomplete Wikidata JSON array.")


def compact_identity(entity, source_line):
    """Preserve identity fields in their actual languages, without web context."""
    if entity.get("type") != "item" or not ITEM.fullmatch(entity.get("id", "")):
        raise ValueError("Identity cards require Wikidata items.")
    record = {
        "item_id": entity["id"], "lastrevid": entity.get("lastrevid"),
        "modified": entity.get("modified"), **source_line,
    }
    for field in ("labels", "descriptions", "aliases"):
        values = entity.get(field, {})
        record[field] = {language: values[language] for language in LANGUAGES
                         if language in values}
    return record


def has_label(entity):
    return any(isinstance(entity.get("labels", {}).get(language, {}).get("value"), str)
               and entity["labels"][language]["value"].strip() for language in LANGUAGES)


def statement_object(statement, property_id):
    snak = statement.get("mainsnak", {})
    if snak.get("property") != property_id:
        raise ValueError("Statement property differs from its claim group.")
    if statement.get("rank") not in {"normal", "preferred", "deprecated"}:
        raise ValueError("Unrecognized statement rank.")
    if snak.get("snaktype") not in {"value", "somevalue", "novalue"}:
        raise ValueError("Unrecognized main-snak type.")
    if snak["snaktype"] != "value" or snak.get("datatype") != "wikibase-item":
        return None
    value = snak.get("datavalue", {}).get("value")
    if (not isinstance(value, dict) or value.get("entity-type") != "item"
            or not ITEM.fullmatch(value.get("id", ""))):
        raise ValueError("Malformed item-valued statement.")
    return value["id"]


class CandidateSampler:
    """Keep the smallest seeded hashes, independent of dump ordering.

    Input item IDs must be unique; IdentityIndex enforces this while scanning.
    Missing object metadata is retained as a missingness flag after sampling,
    rather than replacing the candidate with an easier one.
    """

    def __init__(self, properties, *, per_relation, seed):
        if (not properties or any(not PROPERTY.fullmatch(p) for p in properties)
                or len(set(properties.values())) != len(properties)
                or any(not isinstance(r, str) or not r for r in properties.values())
                or not isinstance(per_relation, int) or per_relation < 1):
            raise ValueError("Unique properties/relations and a positive sample size are required.")
        self.properties = dict(properties)
        self.per_relation, self.seed = per_relation, seed
        self.heaps = {property_id: [] for property_id in properties}
        self.eligible = Counter()

    def consider(self, entity, source_line):
        if entity.get("type") != "item" or not has_label(entity):
            return
        subject = entity["id"]
        if not ITEM.fullmatch(subject):
            raise ValueError("Malformed subject identifier.")
        for property_id, relation in self.properties.items():
            statements = entity.get("claims", {}).get(property_id, [])
            objects = [(statement_object(s, property_id), s["rank"]) for s in statements]
            selectable = sorted({obj for obj, rank in objects
                                 if obj is not None and rank != "deprecated"})
            if not selectable:
                continue
            self.eligible[property_id] += 1
            priority = int(digest(["subject-sample-v1", self.seed, property_id, subject]), 16)
            heap = self.heaps[property_id]
            # Negated priorities place the largest retained hash at the root.
            if len(heap) == self.per_relation and priority >= -heap[0][0]:
                continue
            chosen = min(selectable, key=lambda obj: digest(
                ["object-sample-v1", self.seed, property_id, subject, obj]))
            row = {
                "candidate_id": f"{property_id}:{subject}:{chosen}",
                "relation": relation, "property_id": property_id,
                "subject_id": subject, "object_id": chosen,
                "subject_identity": compact_identity(entity, source_line),
                "source_objects": sorted({obj for obj, _ in objects if obj is not None}),
                "selection_objects": selectable,
                "statements": statements,
                "sampling_priority": f"{priority:064x}",
                "status": "sampled_graph_claim_requires_semantic_and_temporal_validation",
            }
            entry = (-priority, subject, row)
            if len(heap) == self.per_relation:
                heapq.heapreplace(heap, entry)
            else:
                heapq.heappush(heap, entry)

    def candidates(self):
        return [entry[2] for property_id in sorted(self.heaps)
                for entry in sorted(self.heaps[property_id], key=lambda x: (-x[0], x[1]))]

    def summary(self):
        return {
            "sampling_unit": "subject_property_pair",
            "object_selection": "one_seeded_uniform_distinct_nondeprecated_item_object",
            "subject_label_languages": list(LANGUAGES),
            "eligible_subjects": dict(sorted(self.eligible.items())),
            "sampled_subjects": {p: len(h) for p, h in sorted(self.heaps.items())},
            "seed": self.seed, "per_relation": self.per_relation,
            "properties": self.properties,
            "eligibility": (
                "Item has an English or multilingual-default label and at least one "
                "nondeprecated item-valued statement for the property. No corpus or "
                "model outcome is used. Preferred rank is preserved, not treated as truth."
            ),
        }


class IdentityIndex:
    """A compact same-dump index; duplicate IDs fail rather than overwrite."""

    def __init__(self, path):
        path = Path(path)
        if path.exists():
            raise ValueError("An existing identity index must not be overwritten.")
        self.connection = sqlite3.connect(path)
        self.connection.execute("CREATE TABLE identities (id INTEGER PRIMARY KEY, record TEXT NOT NULL)")
        self.count = 0

    def add(self, entity, source_line):
        if entity.get("type") != "item":
            return
        card = compact_identity(entity, source_line)
        self.connection.execute("INSERT INTO identities VALUES (?, ?)", (
            int(entity["id"][1:]), json.dumps(card, separators=(",", ":"), ensure_ascii=False)))
        self.count += 1

    def get(self, item_id):
        if not ITEM.fullmatch(item_id):
            raise ValueError("Malformed requested item identifier.")
        row = self.connection.execute(
            "SELECT record FROM identities WHERE id = ?", (int(item_id[1:]),)).fetchone()
        return json.loads(row[0]) if row else None

    def commit(self):
        self.connection.commit()

    def close(self):
        self.connection.close()

    def export(self, candidates, output):
        wanted = sorted({item for row in candidates
                         for item in (row["subject_id"], *row["source_objects"])})
        missing, without_labels = [], []

        def records():
            for item in wanted:
                card = self.get(item)
                if card is None:
                    missing.append(item)
                    yield {"item_id": item, "status": "absent_from_source_dump"}
                else:
                    if not has_label(card):
                        without_labels.append(item)
                    yield {**card, "status": "same_dump_identity_metadata"}

        write_jsonl(Path(output), records())
        return {
            "requested_items": len(wanted), "missing_items": missing,
            "items_without_english_or_default_label": without_labels,
        }
