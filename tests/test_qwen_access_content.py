import unittest

from analysis.qwen_access_content import parse_name


class ClosedFinalAnswerTests(unittest.TestCase):
    grammar = {
        "candidates": ["Mara Lin", "Tera Ral"], "target": "Mara Lin",
        "aliases": {"Mara Lin": ["M. Lin"]},
        "sentences": {"Mara Lin": ["Glass Atlas was written by Mara Lin."]},
    }
    options = {"A": "Mara Lin", "B": "Tera Ral"}

    def parse(self, text, shown=False):
        return parse_name(text, self.grammar, options=self.options, options_shown=shown)

    def test_final_formatting_does_not_look_like_missing_knowledge(self):
        for text in ["**Mara Lin**", "The answer is Mara Lin.", "Answer: Mara Lin"]:
            self.assertTrue(self.parse(text)["correct"])

    def test_only_prespecified_complete_relation_sentence_is_accepted(self):
        self.assertTrue(self.parse("Glass Atlas was written by Mara Lin.")["correct"])
        self.assertFalse(self.parse("Maybe Mara Lin, but perhaps Tera Ral.")["correct"])

    def test_labels_require_visible_options_and_consistency(self):
        self.assertFalse(self.parse("A")["correct"])
        self.assertTrue(self.parse("A", shown=True)["correct"])
        self.assertFalse(self.parse("B: Mara Lin", shown=True)["correct"])

    def test_wrong_candidate_and_unlisted_alias_do_not_receive_credit(self):
        self.assertFalse(self.parse("Tera Ral")["correct"])
        self.assertFalse(self.parse("Lin")["correct"])
        self.assertTrue(self.parse("M. Lin")["correct"])


if __name__ == "__main__":
    unittest.main()
