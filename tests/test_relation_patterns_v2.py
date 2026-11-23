import unittest

from natural.relation_patterns_v2 import classify


class RelationPatternsTest(unittest.TestCase):
    def test_bibliographic_and_credit_forms(self):
        examples = [
            ("River Light by Mara Hale", "River Light", "Mara Hale", "author"),
            ("River Light (1997)\ndirected by Mara Hale; starring someone.",
             "River Light", "Mara Hale", "director"),
            ("Luma Cars was an automobile company established by Mara Hale.",
             "Luma Cars", "Mara Hale", "founder"),
            ("Luma Cars was founded in 1971 by Mara Hale.",
             "Luma Cars", "Mara Hale", "founder"),
        ]
        for example in examples:
            self.assertEqual(classify(*example)[0], "unflagged_rule_match")

    def test_coreference_and_location_are_only_review_hints(self):
        examples = [
            ("Mara Hale travelled widely. She was born in the small town of Riverton.",
             "Mara Hale", "Riverton", "birthplace"),
            ("Luma Cars is based in Riverton.", "Luma Cars", "Riverton", "headquarters"),
            ("Mara Hale's River Light is on sale.", "River Light", "Mara Hale", "author"),
        ]
        for example in examples:
            status, found = classify(*example)
            self.assertEqual(status, "guarded_or_context_candidate")
            self.assertTrue(all(row["review_flags"] for row in found))

    def test_association_and_inverted_relations_do_not_pass(self):
        examples = [
            ("Mara Hale teaches at Riverton University.", "Mara Hale", "Riverton University", "education"),
            ("River Light stars Mara Hale.", "River Light", "Mara Hale", "director"),
            ("Mara Hale works for Luma Cars.", "Luma Cars", "Mara Hale", "founder"),
            ("River Light by Mara Hale", "Mara Hale", "River Light", "author"),
        ]
        for example in examples:
            self.assertEqual(classify(*example)[0], "no_rule_match")

    def test_negation_questions_quotes_and_substring_overlap_are_guarded(self):
        examples = [
            ("Was River Light by Mara Hale?", "River Light", "Mara Hale", "author"),
            ('The false claim says "River Light by Mara Hale".', "River Light", "Mara Hale", "author"),
            ("It wasn't River Light by Mara Hale.", "River Light", "Mara Hale", "author"),
            ("Mara Hale's River Light by Mara Hale",
             "Mara Hale's River Light", "Mara Hale", "author"),
        ]
        for example in examples:
            self.assertEqual(classify(*example)[0], "guarded_or_context_candidate")


if __name__ == "__main__":
    unittest.main()
