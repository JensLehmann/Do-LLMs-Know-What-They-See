import random
import unittest
from unittest.mock import patch

from natural.dbpedia_candidates import CandidateSample
from natural.dbpedia_coverage import ONTOLOGY


class DBpediaCandidateTest(unittest.TestCase):
    def test_union_is_subject_balanced_and_retains_predicate_provenance(self):
        triples = [(f"urn:s:{i}", ONTOLOGY + prop, f"urn:o:{j}")
                   for i in range(30) for j in range(i % 5 + 1)
                   for prop in ("education", "almaMater")]
        first = CandidateSample({"education": ["education", "almaMater"]}, 6, 17)
        for triple in triples:
            first.add(*triple)
        shuffled = triples + triples
        random.Random(18).shuffle(shuffled)
        second = CandidateSample({"education": ["education", "almaMater"]}, 6, 17)
        for triple in shuffled:
            second.add(*triple)
        self.assertEqual(list(first.rows()), list(second.rows()))
        self.assertEqual(len(list(first.rows())), 6)
        for row in first.rows():
            self.assertEqual({a["predicate"] for a in row["source_assertions"]},
                             {ONTOLOGY + "education", ONTOLOGY + "almaMater"})
            i = int(row["subject_iri"].rsplit(":", 1)[-1])
            self.assertEqual(len(row["source_objects"]), i % 5 + 1)

    def test_hash_ties_use_exact_iri_order(self):
        with patch("natural.dbpedia_candidates.stable_seed", return_value=1):
            sample = CandidateSample({"founder": ["founder"]}, 2, 17)
            for subject in ("urn:z", "urn:b", "urn:a", "urn:y"):
                sample.add(subject, ONTOLOGY + "founder", "urn:o")
            self.assertEqual([r["subject_iri"] for r in sample.rows()], ["urn:a", "urn:b"])
