from copy import deepcopy
import unittest

from exposurelab.io import digest
from natural.current_audit import sample_audit
from natural.passage_audit import prompt
from natural.wikidata_query import ENTITY
from tests.test_current_passage_packet import fixture


def inputs():
    candidate, entities, passage = fixture()
    row = {
        "candidate_id": candidate["candidate_id"], "relation": candidate["relation"],
        "subject_iri": ENTITY + candidate["subject_id"],
        "object_iri": ENTITY + candidate["object_id"],
        "status": "corpus_retrieved_semantic_validation_pending",
        "queries": {"pair_passages": {"documents": [passage]}},
    }
    return candidate, entities, passage, row


class CurrentAuditTests(unittest.TestCase):
    def test_duplicates_share_one_judgment_and_keep_each_occurrence(self):
        candidate, entities, passage, row = inputs()
        row["queries"]["pair_passages"]["documents"].append(
            {**passage, "doc_ix": "a-second-document"})
        result = sample_audit([candidate], entities, [row], [candidate["candidate_id"]],
                              per_relation=50, seed=9)
        self.assertEqual(len(result["items"]), 1)
        self.assertEqual(len(result["plan"]["frame"][0]["occurrences"]), 2)
        stratum = result["plan"]["strata"][0]
        self.assertEqual(stratum["population_contexts"], 1)
        self.assertEqual(stratum["inclusion_probability"], 1)
        self.assertEqual(stratum["unfilled_allocation"], 49)
        self.assertNotIn("a-second-document", prompt(result["items"][0]))
        for secret in ("SECRET_JUDGMENT", "SECRET_SOURCE", "SECRET_KG_STATEMENT",
                       "SECRET_EXTRACTOR_LABEL"):
            self.assertNotIn(secret, prompt(result["items"][0]))

    def test_random_sampling_is_stable_without_depending_on_input_order(self):
        candidate, entities, passage, row = inputs()
        documents = []
        for i in range(20):
            text = passage["text"] + f" Context {i}."
            documents.append({**passage, "text": text, "text_sha256": digest(text)})
        row["queries"]["pair_passages"]["documents"] = documents
        first = sample_audit([candidate], entities, [row], [candidate["candidate_id"]],
                             per_relation=4, seed=13)
        row["queries"]["pair_passages"]["documents"].reverse()
        second = sample_audit([candidate], entities, [row], [candidate["candidate_id"]],
                              per_relation=4, seed=13)
        self.assertEqual(first["items"], second["items"])
        self.assertEqual(first["plan"]["strata"][0]["inclusion_probability"], .2)
        self.assertEqual(sum(r["selected"] for r in first["plan"]["frame"]), 4)

    def test_exclusions_and_unavailable_passages_never_become_negative_labels(self):
        candidate, entities, passage, row = inputs()
        excluded = sample_audit([candidate], entities, [row], [], per_relation=3, seed=1)
        self.assertEqual(excluded["items"], [])
        self.assertEqual(excluded["plan"]["excluded_observed_candidate_ids"],
                         [candidate["candidate_id"]])
        row["queries"]["pair_passages"]["documents"] = [{"availability": "blocked"}]
        missing = sample_audit([candidate], entities, [row], [candidate["candidate_id"]],
                               per_relation=3, seed=1)
        self.assertEqual(missing["items"], [])
        self.assertEqual(missing["plan"]["passage_availability"], {"blocked": 1})
        self.assertIsNone(missing["plan"]["strata"][0]["inclusion_probability"])

    def test_corrupt_or_mismatched_records_stop_preparation(self):
        candidate, entities, passage, row = inputs()
        for key, value in (("object_iri", ENTITY + "Q3"),
                           ("status", "partial"), ("relation", "award")):
            changed = {**row, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                sample_audit([candidate], entities, [changed], [candidate["candidate_id"]],
                             per_relation=2, seed=1)
        broken = deepcopy(row)
        broken["queries"]["pair_passages"]["documents"][0]["text"] += " Changed."
        with self.assertRaisesRegex(ValueError, "original text"):
            sample_audit([candidate], entities, [broken], [candidate["candidate_id"]],
                         per_relation=2, seed=1)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            sample_audit([candidate], entities, [row, row], [candidate["candidate_id"]],
                         per_relation=2, seed=1)
        with self.assertRaisesRegex(ValueError, "unknown"):
            sample_audit([candidate], entities, [row], ["P69:Q3:Q4"],
                         per_relation=2, seed=1)


if __name__ == "__main__":
    unittest.main()
