import unittest

from analysis.natural_corpus_profile import count_bin, corpus_profile, source_label


class CorpusProfileTest(unittest.TestCase):
    def test_unknown_is_separate_from_zero_and_decades_are_fixed(self):
        self.assertEqual([count_bin(x) for x in (None, 0, 1, 9, 10, 10000)],
                         ["unknown", "0", "1–9", "1–9", "10–99", "10000+"])
        with self.assertRaises(ValueError):
            count_bin(True)

    def test_repeated_document_records_are_not_independent_documents(self):
        doc = {"availability": "retrieved", "index": "i", "doc_ix": 4,
               "metadata": {"metadata": {"source": "declared-source"}}}
        observations = [{"candidate_id": str(i), "relation": "r",
                         "queries": {"pair_passages": {"documents": [doc], "approx": True}}}
                        for i in range(2)]
        units = [{"candidate_id": str(i), "split": "test",
                  "corpus_counts": {"subject_phrase": 0, "object_phrase": None},
                  "corpus_approximation": {}, "source_annotation_counts": {"annotation_inputs": 1},
                  "detected_affirmative_evidence": i} for i in range(2)]
        report = corpus_profile(observations, units)
        self.assertEqual(report["coverage"]["accessible_document_records"], 2)
        self.assertEqual(report["unique_identified_documents"], 1)
        self.assertEqual(report["document_sources"]["declared-source"]["unique_identified_documents"], 1)
        self.assertEqual(report["frequency_coverage"]["test/object"]["unknown"]["candidates"], 2)
        self.assertEqual(report["frequency_coverage"]["test/subject"]["0"]["with_detected_assertion"], 1)

    def test_pile_component_uses_recorded_metadata_not_shard_number(self):
        doc = {"metadata": {"path": "17.jsonl",
                            "metadata": {"meta": {"pile_set_name": "OpenWebText2"}}}}
        self.assertEqual(source_label(doc), "pile:OpenWebText2")


if __name__ == "__main__":
    unittest.main()
