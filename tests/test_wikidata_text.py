from io import BytesIO
import unittest

from exposurelab.io import digest
from natural.wikidata_text import extract_rows, wanted_entities


class WikidataTextTests(unittest.TestCase):
    def test_text_and_missingness_are_preserved_without_temporal_claim(self):
        raw = "Q1\tUnrequested\nQ2\t  Café\twith tab  \r\nQ3\tOther\n".encode()
        found, summary = extract_rows(BytesIO(raw), {"Q2", "Q4"})
        self.assertEqual(found["Q2"]["text"], "  Café\twith tab  ")
        self.assertEqual(found["Q2"]["text_sha256"], digest("  Café\twith tab  "))
        self.assertIsNone(found["Q2"]["snapshot_timestamp"])
        self.assertFalse(found["Q2"]["historical_revision_verified"])
        self.assertEqual(summary["missing_entities"], ["Q4"])
        self.assertEqual(summary["source_rows_scanned"], 3)

    def test_duplicates_malformed_rows_and_excessive_lines_stop(self):
        for raw in (b"Q1\tA\nQ1\tA\n", b"Q1 no delimiter\n", b"Q0\tInvalid ID\n", b"Q1\t \n"):
            with self.assertRaises(ValueError):
                extract_rows(BytesIO(raw), {"Q1"})
        with self.assertRaises(ValueError):
            extract_rows(BytesIO(b"Q1\t" + b"A" * 30), {"Q1"}, maximum_line_bytes=16)

    def test_candidate_context_includes_all_alternative_objects(self):
        wanted = wanted_entities([{
            "subject_id": "Q1", "object_id": "Q2", "source_objects": ["Q2", "Q3"]}])
        self.assertEqual(wanted, {"Q1", "Q2", "Q3"})
        with self.assertRaises(ValueError):
            wanted_entities([{"subject_id": "Q0", "object_id": "Q2", "source_objects": []}])


if __name__ == "__main__":
    unittest.main()
