import unittest

from natural.relation_evidence import display_text, relation_matches


class RelationEvidenceTest(unittest.TestCase):
    def test_direct_and_inverse_relations(self):
        cases = {
            "birthplace": "Person was born in Place.",
            "education": "Person attended Place.",
            "award": "Place was awarded to Person.",
            "founder": "Place founded Person.",
            "headquarters": "Person is headquartered in Place.",
            "author": "Place wrote Person.",
            "director": "Place directed Person.",
            "publisher": "Person was published by Place.",
        }
        for relation, text in cases.items():
            with self.subTest(relation=relation):
                self.assertTrue(any(not x["review_flags"] for x in relation_matches(
                    text, "Person", "Place", relation)))

    def test_cooccurrence_and_wrong_predicates_do_not_become_affirmative(self):
        for relation, text in (
            ("birthplace", "Person visited Place."),
            ("education", "Person taught at Place."),
            ("founder", "Place joined Person."),
            ("headquarters", "Person is based in Place."),
            ("author", "Person is an artwork by Place."),
        ):
            self.assertEqual(relation_matches(text, "Person", "Place", relation), [])

    def test_quoted_claim_question_and_uncertainty_are_guarded(self):
        for text in (
            'Someone wrote "Person was born in Place".',
            "Is it true Person was born in Place?",
            "People falsely claimed Person was born in Place.",
            "If Person was born in Place, the answer follows.",
        ):
            matches = relation_matches(text, "Person", "Place", "birthplace")
            self.assertTrue(matches)
            self.assertTrue(all(x["review_flags"] for x in matches))
        self.assertEqual(relation_matches("Person was not born in Place.",
                                          "Person", "Place", "birthplace"), [])

    def test_name_boundaries_and_literal_regex_characters(self):
        self.assertFalse(relation_matches("OtherPerson was born in Placebo.",
                                           "Person", "Place", "birthplace"))
        self.assertTrue(relation_matches("A. (B) attended C+D.", "A. (B)", "C+D", "education"))

    def test_span_display_does_not_join_words_at_api_boundaries(self):
        self.assertEqual(display_text([["by", None], ["Name", "0"], ["in town", None]]),
                         "by Name in town")


if __name__ == "__main__":
    unittest.main()
