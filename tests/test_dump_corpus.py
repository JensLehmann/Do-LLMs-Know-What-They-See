import copy
from pathlib import Path
import tempfile
import unittest

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from natural import dump_corpus
from natural.dump_corpus import entity_surface, load_frame, prepare, query_plan
from natural.wikidata_dump import CandidateSampler, IdentityIndex
from tests.test_wikidata_dump import item

INDEX = "v4_olmo-mix-1124_llama"
OPTIONS = {"index": INDEX, "maxnum": 10, "max_disp_len": 1024,
           "max_clause_freq": 50000, "max_diff_tokens": 100}


def fixture(folder):
    folder.mkdir()
    subject, obj = item(1, [100, 101]), item(100)
    subject["labels"] = {"en": {"language": "en", "value": "Book (title)"}}
    sampler = CandidateSampler({"P19": "birthplace"}, per_relation=1, seed=42)
    index = IdentityIndex(folder / "index.sqlite")
    try:
        for n, entity in enumerate((obj, subject), 2):
            line = {"line_number": n, "line_sha256": str(n) * 64}
            index.add(entity, line)
            sampler.consider(entity, line)
        candidates = sampler.candidates()
        index.export(candidates, folder / "entities.jsonl")
    finally:
        index.close()
    write_jsonl(folder / "candidates.jsonl", candidates)
    source = {"publisher_sha1": "a" * 40, "bytes": 1000}
    policy = {"source": source, "properties": {"P19": "birthplace"}}
    atomic_json(folder / "policy.json", policy)
    manifest = {
        "status": "verified_dump_candidate_frame_validation_pending",
        "source": source, "archive_sha1": source["publisher_sha1"],
        "archive_sha256": "b" * 64, "compressed_bytes": source["bytes"],
        "policy_sha256": file_digest(folder / "policy.json"),
        "candidates_sha256": file_digest(folder / "candidates.jsonl"),
        "entities_sha256": file_digest(folder / "entities.jsonl"),
        "sampling": sampler.summary(),
    }
    atomic_json(folder / "complete.json", manifest)
    return candidates[0]


class DumpCorpusTests(unittest.TestCase):
    def test_verified_join_and_literal_label_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "frame"
            fixture(folder)
            candidates, entities, _ = load_frame(
                folder, expected_manifest_sha256=file_digest(folder / "complete.json"))
            candidate = copy.deepcopy(candidates[0])
            # Exercise both available and explicitly missing alternatives.
            candidate["object_id"] = "Q100"
            candidate["candidate_id"] = "P19:Q1:Q100"
            plan = query_plan(candidate, entities, OPTIONS)
            self.assertEqual(plan["surfaces"]["subject"]["surface"], "Book (title)")
            self.assertEqual(plan["requests"]["pair_passages"]["query"], "Book (title) AND Entity 100")
            candidate["object_id"] = "Q101"
            candidate["candidate_id"] = "P19:Q1:Q101"
            missing = query_plan(candidate, entities, OPTIONS)
            self.assertEqual(set(missing["requests"]), {"subject_phrase"})
            self.assertEqual(missing["surfaces"]["object"]["status"], "identity_absent_from_source_dump")
            self.assertNotIn("evidence_status", missing)
            with self.assertRaisesRegex(ValueError, "verified corpus index"):
                query_plan(candidate, entities, {**OPTIONS, "index": "unverified"})
            candidate["candidate_id"] = "P19:Q1:Q100"
            with self.assertRaisesRegex(ValueError, "query endpoints"):
                query_plan(candidate, entities, OPTIONS)

    def test_old_aliases_do_not_replace_missing_labels(self):
        record = {"item_id": "Q1", "status": "same_dump_identity_metadata",
                  "labels": {}, "aliases": {"en": [{"language": "en", "value": "Old name"}]}}
        self.assertEqual(entity_surface("Q1", {"Q1": record}, INDEX)["status"],
                         "missing_english_or_multilingual_default_label")

    def test_corrupt_frame_and_wrong_manifest_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "frame"
            fixture(folder)
            with self.assertRaisesRegex(ValueError, "pinned identity"):
                load_frame(folder, expected_manifest_sha256="0" * 64)
            expected = file_digest(folder / "complete.json")
            with (folder / "entities.jsonl").open("a") as stream:
                stream.write("{}\n")
            with self.assertRaisesRegex(ValueError, "entities file"):
                load_frame(folder, expected_manifest_sha256=expected)

    def test_inconsistent_statement_inventory_is_rejected_even_with_new_file_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "frame"
            candidate = fixture(folder)
            candidate["source_objects"] = ["Q999"]
            write_jsonl(folder / "candidates.jsonl", [candidate])
            manifest = read_json(folder / "complete.json")
            manifest["candidates_sha256"] = file_digest(folder / "candidates.jsonl")
            atomic_json(folder / "complete.json", manifest)
            with self.assertRaisesRegex(ValueError, "object/statement"):
                load_frame(folder, expected_manifest_sha256=file_digest(folder / "complete.json"))

    def test_preparation_is_offline_explicit_and_preserves_prior_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate = fixture(root / "frame")
            policy = {
                **OPTIONS, "frame_manifest_sha256": file_digest(root / "frame/complete.json"),
                "processor_sha256": file_digest(Path(dump_corpus.__file__)),
                "selected_candidate_ids": [candidate["candidate_id"]],
                "maximum_distinct_requests": 4,
            }
            atomic_json(root / "policy.json", policy)
            prepare(root / "frame", root / "policy.json", root / "output")
            report = read_json(root / "output/complete.json")
            self.assertEqual(report["status"], "queries_prepared_not_executed")
            self.assertEqual(report["candidates"], 1)
            self.assertGreater(report["distinct_requests"], 0)
            self.assertEqual(len(list(read_jsonl(root / "output/plans.jsonl"))), 1)
            with self.assertRaisesRegex(ValueError, "fresh"):
                prepare(root / "frame", root / "policy.json", root / "output")


if __name__ == "__main__":
    unittest.main()
