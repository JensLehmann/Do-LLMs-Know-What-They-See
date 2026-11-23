import bz2
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from natural.wikidata_dump import (
    CandidateSampler, IdentityIndex, bounded_lines, decompress_chunks, entity_records,
    prefetch_chunks,
)


def item(number, objects=()):
    return {
        "id": f"Q{number}", "type": "item", "lastrevid": number,
        "modified": "2026-10-18T12:00:00Z",
        "labels": {"mul": {"language": "mul", "value": f"Entity {number}"}},
        "descriptions": {"en": {"language": "en", "value": "test entity"}},
        "aliases": {"en": [{"language": "en", "value": f"Alias {number}"}]},
        "claims": {"P19": [
            {"id": f"Q{number}${obj}", "rank": "normal",
             "mainsnak": {"property": "P19", "snaktype": "value",
                          "datatype": "wikibase-item",
                          "datavalue": {"value": {"entity-type": "item", "id": f"Q{obj}"}}},
             "qualifiers": {"P585": [{"snaktype": "somevalue", "property": "P585"}]},
             "references": [{"hash": f"source-{obj}"}]} for obj in objects]},
    }


def dump(items):
    return b"[\n" + b",\n".join(json.dumps(i).encode() for i in items) + b"\n]\n"


class WikidataDumpTests(unittest.TestCase):
    def test_prefetch_preserves_order_and_producer_errors(self):
        self.assertEqual(list(prefetch_chunks(iter([b"a", b"b", b"c"]), capacity=1)),
                         [b"a", b"b", b"c"])
        def broken():
            yield b"a"
            raise ValueError("source incomplete")
        iterator = prefetch_chunks(broken(), capacity=1)
        self.assertEqual(next(iterator), b"a")
        with self.assertRaisesRegex(ValueError, "source incomplete"):
            next(iterator)
        iterator = prefetch_chunks(iter([b"a"] * 1000), capacity=1)
        next(iterator)
        iterator.close()

    def test_concatenated_streams_and_arbitrary_chunk_boundaries(self):
        raw = dump([item(1, [9]), item(2)])
        compressed = bz2.compress(raw[:31]) + bz2.compress(raw[31:200]) + bz2.compress(raw[200:])
        for stride in (1, 7, len(compressed)):
            with self.subTest(stride=stride):
                chunks = (compressed[i:i + stride] for i in range(0, len(compressed), stride))
                rows = list(entity_records(decompress_chunks(
                    chunks, maximum_output_bytes=len(raw), block_bytes=11)))
                self.assertEqual([entity["id"] for entity, _ in rows], ["Q1", "Q2"])
                self.assertEqual(rows[0][1]["line_number"], 2)

    def test_truncated_and_malformed_streams_cannot_complete(self):
        raw = dump([item(1)])
        compressed = bz2.compress(raw)
        for data in (b"", compressed[:-1], compressed + b"garbage"):
            with self.subTest(data=data[-10:]):
                with self.assertRaises((ValueError, OSError)):
                    list(decompress_chunks([data], maximum_output_bytes=len(raw)))
        with self.assertRaises(ValueError):
            list(decompress_chunks([compressed], maximum_output_bytes=len(raw) - 1))
        for data in (raw[:-2], raw.replace(b"\n]", b",\n]"),
                     raw + b"{}\n", b"{}\n", dump([item(1), item(2)]).replace(b"},\n", b"}\n")):
            with self.subTest(data=data[-30:]):
                with self.assertRaises(ValueError):
                    list(entity_records([data]))
        with self.assertRaises(ValueError):
            list(bounded_lines([b"12", b"345"], maximum_line_bytes=4))

    def test_sample_is_order_invariant_and_preserves_all_statement_context(self):
        entities = [item(n, [100, 101]) for n in range(1, 30)]
        bad = copy.deepcopy(entities[0]["claims"]["P19"][0])
        bad["rank"] = "deprecated"
        bad["mainsnak"]["datavalue"]["value"]["id"] = "Q999"
        for entity in entities:
            entity["claims"]["P19"].append(bad)
        outputs = []
        for order in (entities, list(reversed(entities))):
            sampler = CandidateSampler({"P19": "birthplace"}, per_relation=4, seed=42)
            for entity in order:
                sampler.consider(entity, {"line_number": int(entity["id"][1:])})
            outputs.append(sampler.candidates())
            self.assertEqual(sampler.summary()["eligible_subjects"], {"P19": 29})
        self.assertEqual(outputs[0], outputs[1])
        for row in outputs[0]:
            self.assertEqual(row["selection_objects"], ["Q100", "Q101"])
            self.assertIn("Q999", row["source_objects"])
            self.assertNotEqual(row["object_id"], "Q999")
            self.assertEqual(row["statements"][0]["references"], [{"hash": "source-100"}])
            self.assertIn("P585", row["statements"][0]["qualifiers"])

    def test_unknown_values_and_missing_subject_labels_are_not_silently_eligible(self):
        sampler = CandidateSampler({"P19": "birthplace"}, per_relation=3, seed=5)
        no_label = item(1, [2])
        no_label["labels"] = {"de": {"language": "de", "value": "Beispiel"}}
        unknown = item(2, [3])
        unknown["claims"]["P19"][0]["mainsnak"] = {"property": "P19", "snaktype": "somevalue"}
        deprecated = item(3, [4])
        deprecated["claims"]["P19"][0]["rank"] = "deprecated"
        for entity in (no_label, unknown, deprecated):
            sampler.consider(entity, {})
        self.assertEqual(sampler.candidates(), [])
        mixed = item(4, [5])
        mixed["claims"]["P19"].extend(unknown["claims"]["P19"])
        sampler.consider(mixed, {})
        self.assertEqual(len(sampler.candidates()[0]["statements"]), 2)
        broken = item(6, [7])
        broken["claims"]["P19"][0]["mainsnak"]["property"] = "P69"
        with self.assertRaises(ValueError):
            sampler.consider(broken, {})

    def test_same_dump_index_resolves_earlier_objects_and_preserves_missingness(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = IdentityIndex(Path(tmp) / "index.sqlite")
            try:
                obj = item(100)
                subject = item(1, [100, 101])
                index.add(obj, {"line_number": 2})
                index.add(subject, {"line_number": 3})
                sampler = CandidateSampler({"P19": "birthplace"}, per_relation=1, seed=42)
                sampler.consider(subject, {"line_number": 3})
                index.commit()
                output = Path(tmp) / "entities.jsonl"
                report = index.export(sampler.candidates(), output)
                self.assertEqual(report["missing_items"], ["Q101"])
                rows = {row["item_id"]: row for row in map(json.loads, output.read_text().splitlines())}
                self.assertEqual(rows["Q100"]["line_number"], 2)
                self.assertEqual(rows["Q100"]["labels"]["mul"]["language"], "mul")
                self.assertEqual(rows["Q101"]["status"], "absent_from_source_dump")
                with self.assertRaises(sqlite3.IntegrityError):
                    index.add(subject, {})
            finally:
                index.close()


if __name__ == "__main__":
    unittest.main()
