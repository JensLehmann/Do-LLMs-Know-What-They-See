import unittest

from natural.dbpedia_coverage import scan


class DBpediaCoverageTest(unittest.TestCase):
    def test_unicode_iri_and_multivalued_subject(self):
        result = scan([
            "<http://dbpedia.org/resource/A> <http://dbpedia.org/ontology/award> "
            "<http://dbpedia.org/resource/X> .",
            "<http://dbpedia.org/resource/A> <http://dbpedia.org/ontology/award> "
            "<http://dbpedia.org/resource/Y> .",
            "<http://dbpedia.org/resource/Jesse_B._Martin> "
            "<http://dbpedia.org/ontology/occupation> "
            "<http://erbstchurch.ca/who-we-are/history/\u00a0Erb> .",
        ])
        self.assertEqual(result["total_triples"], 3)
        self.assertEqual(result["inspected_relations"]["award"]["triples"], 2)
        self.assertEqual(result["inspected_relations"]["award"]["unique_subjects"], 1)

    def test_unsupported_syntax_is_not_silently_dropped(self):
        for line in ('<s> <p> "literal" .', '<s> <p> <object with spaces> .',
                     r"<s> <p> <\u0041> ."):
            with self.subTest(line=line), self.assertRaises(ValueError):
                scan([line])
