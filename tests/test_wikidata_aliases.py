import io
from pathlib import Path
import tarfile
import tempfile
import unittest

from natural.wikidata_aliases import entity_rows, inventory


class WikidataAliasTests(unittest.TestCase):
    def archive(self, root, text):
        path = Path(root) / "aliases.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for name, data in [("wikidata5m_entity.txt", text.encode()),
                               ("wikidata5m_relation.txt", b"P50\tauthor\n")]:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return path

    def candidates(self):
        return [{"subject_id": "Q1", "object_id": "Q2", "source_objects": ["Q2", "Q4"]}]

    def test_collision_counts_are_per_entity_and_missing_items_remain_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.archive(tmp, "Q1\tA\t a \tOther\nQ2\tB\nQ3\tA\n")
            entities, risks, report = inventory(path, self.candidates(), maximum_examples=1)
        by_key = {row["risk_key"]: row for row in risks}
        self.assertEqual(by_key["a"]["global_item_count"], 2)
        self.assertTrue(by_key["a"]["examples_truncated"])
        self.assertEqual(by_key["a"]["candidate_item_ids"], ["Q1"])
        self.assertEqual(report["missing_candidate_entities"], ["Q4"])
        self.assertEqual(entities[0]["source_aliases"], ["A", " a ", "Other"])

    def test_duplicate_entity_rows_are_not_silently_double_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.archive(tmp, "Q1\tA\nQ1\tB\n")
            with self.assertRaises(ValueError):
                inventory(path, self.candidates())

    def test_whitespace_and_case_risk_keys_do_not_merge_entities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.archive(tmp, "Q1\tSome Name\nQ2\tsome  name\nQ4\tUnrelated\n")
            entities, risks, report = inventory(path, self.candidates())
        self.assertEqual(len(entities), 3)
        shared = next(row for row in risks if row["risk_key"] == "some name")
        self.assertEqual(shared["candidate_item_ids"], ["Q1", "Q2"])
        self.assertEqual(report["keys_shared_by_candidate_entities"], 1)

    def test_empty_aliases_are_recorded_without_becoming_query_surfaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.archive(tmp, "Q1\tA\t\nQ2\t \nQ4\tC\n")
            entities, risks, report = inventory(path, self.candidates())
        self.assertEqual(report["candidate_entities_without_usable_aliases"], ["Q2"])
        self.assertEqual(report["candidate_empty_alias_fields"], 2)
        self.assertNotIn("", {row["risk_key"] for row in risks})

    def test_large_source_alias_row_is_not_truncated(self):
        alias = "x" * 2_500_000
        with tempfile.TemporaryDirectory() as tmp:
            path = self.archive(tmp, "Q1\t" + alias + "\n")
            rows = list(entity_rows(path, maximum_rows=2))
        self.assertEqual(rows, [("Q1", [alias])])


if __name__ == "__main__":
    unittest.main()
