import unittest

from analysis.cross_natural_data import assemble_units, COUNT_QUERIES
from exposurelab.io import digest


def fixture(model, asserted):
    unit = {"candidate_id": "P50:Q1:Q2", "subject_id": "Q1", "target_id": "Q2",
            "relation": "author", "split": "test", "block_id": "b",
            "detected_affirmative_evidence": 1, "corpus_counts": {"wrong_prior_index": 999}}
    requests = {k: {"index": model, "query": k, "query_type": "count"} for k in COUNT_QUERIES}
    requests["pair_passages"] = {"index": model, "query": "pair", "query_type": "search_docs"}
    plan = {"candidate_id": unit["candidate_id"], "requests": requests}
    doc = {"availability": "retrieved", "text_sha256": digest("text " + model)}
    queries = {k: {"request": v, "request_sha256": digest(v), "count": 3, "approx": False}
               for k, v in requests.items()}
    queries["pair_passages"]["documents"] = [doc]
    row = {"candidate_id": unit["candidate_id"], "candidate_plan_sha256": digest(plan),
           "status": "corpus_retrieved_semantic_validation_pending", "relation": "author",
           "subject_iri": "http://www.wikidata.org/entity/Q1",
           "object_iri": "http://www.wikidata.org/entity/Q2", "queries": queries}
    aid = "A" + digest([unit["candidate_id"], doc["text_sha256"]])[:24]
    annotation = {
        "audit_id": aid, "decision_route": "initial_unanimity",
        "judgment": {"passage_evidence": {"label": "asserted" if asserted else "no_claim"},
                     "subject_identity": {"label": "mentioned"}, "object_identity": {"label": "mentioned"}},
        "occurrences": [{"model": model, "index": model, "candidate_id": unit["candidate_id"],
                         "document_position": 0, "document_record_sha256": digest(doc),
                         "request_sha256": digest(requests["pair_passages"])}],
    }
    return unit, plan, row, annotation


class CrossNaturalDataTest(unittest.TestCase):
    def test_labels_and_counts_follow_own_index_without_changing_split(self):
        unit, plan, row, annotation = fixture("other_index", False)
        result = assemble_units([unit], "other_index", [plan], [row], [annotation])[0]
        self.assertEqual(result["detected_affirmative_evidence"], 0)
        self.assertEqual(result["corpus_counts"], dict.fromkeys(COUNT_QUERIES, 3))
        self.assertEqual(result["split"], "test")
        self.assertEqual(result["block_id"], "b")
        self.assertEqual(unit["detected_affirmative_evidence"], 1)

    def test_pending_query_or_unannotated_text_cannot_be_silently_negative(self):
        unit, plan, row, annotation = fixture("a", True)
        with self.assertRaises(ValueError):
            assemble_units([unit], "a", [plan], [row], [])
        del row["queries"]["subject_phrase"]
        with self.assertRaises(ValueError):
            assemble_units([unit], "a", [plan], [row], [annotation])


if __name__ == "__main__":
    unittest.main()
