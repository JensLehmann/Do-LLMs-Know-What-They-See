import unittest

from natural.corpus import INDEXES
from natural.corpus_sample import query_plan, summarize, surface


class CorpusSampleTest(unittest.TestCase):
    def test_surface_preserves_removed_context_without_query_tuning(self):
        result = surface({"english_labels": ["The Good Mother (1988 film)"]})
        self.assertEqual(result["surface"], "The Good Mother")
        self.assertEqual(result["removed_title_qualifier"], "1988 film")
        self.assertEqual(surface({"english_labels": []})["status"], "missing_english_label")
        self.assertEqual(surface({"english_labels": ["A OR B"]})["status"],
                         "unsupported_query_surface")

    def test_unavailable_surface_does_not_create_zero_pair_count(self):
        entities = {"s": {"english_labels": []}, "o": {"english_labels": ["An Object"]}}
        policy = {"index": INDEXES[0]}
        surfaces, plan = query_plan(
            {"canonical_subject_iri": "s", "canonical_object_iri": "o"}, entities, policy)
        self.assertEqual(set(plan), {"object_phrase"})
        self.assertEqual(surfaces["subject"]["status"], "missing_english_label")

    def test_pair_parameters_and_blocked_documents_are_preserved_in_summary(self):
        policy = {"index": INDEXES[0], "max_clause_freq": 50000,
                  "max_diff_tokens": 100, "maxnum": 10, "max_disp_len": 1024}
        _, plan = query_plan(
            {"canonical_subject_iri": "s", "canonical_object_iri": "o"},
            {"s": {"english_labels": ["Subject"]}, "o": {"english_labels": ["Object"]}}, policy)
        self.assertEqual(plan["pair_passages"]["max_diff_tokens"], 100)
        self.assertEqual(plan["pair_proximity_count"]["max_clause_freq"], 50000)
        summary = summarize([{"relation": "test", "queries": {
            "pair_proximity_count": {"approx": True, "evidence_status": "detected"},
            "pair_passages": {"documents": [{"doc_ix": 4, "availability": "blocked"}]},
        }}])["test"]
        self.assertEqual(summary["candidates_with_retrieved_passages"], 0)
        self.assertEqual(summary["passage_availability"], {"blocked": 1})
        self.assertEqual(summary["approximate_pair_counts"], 1)


if __name__ == "__main__":
    unittest.main()
