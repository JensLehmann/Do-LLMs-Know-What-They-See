import copy
import unittest

from natural.citation_spans import locate, validate_with_spans


class CitationSpanTests(unittest.TestCase):
    def test_nonbreaking_space_and_linebreak_offsets(self):
        text = "Before. The film was\u00a0 directed\nby Ann. After."
        match = locate("The film was directed by Ann.", text)
        self.assertEqual(text[match["start"]:match["end"]], "The film was\u00a0 directed\nby Ann.")
        self.assertEqual(match["match"], "unicode-whitespace-only-v1")

    def test_words_punctuation_and_homoglyphs_cannot_be_repaired(self):
        for quote in ["Alice won.", "Alice did win.", "Alice did not win!", "Alіce did not win."]:
            with self.assertRaises(ValueError):
                locate(quote, "Alice did not win.")

    def test_original_model_output_is_unchanged_and_strict_schema_still_applies(self):
        item = {"audit_id": "A1", "sources": [
            {"source_id": "passage", "text": "A\u00a0wrote B."},
            {"source_id": "reference", "text": "A wrote B."}]}
        judgment = {
            "audit_id": "A1", "subject_identity": "match", "object_identity": "match",
            "passage_evidence": "affirmative", "kg_status": "supported", "issues": [],
            "needs_more_context": False, "passage_rationale": "Direct assertion.",
            "kg_rationale": "Reference supports it.",
            "citations": [{"source_id": "passage", "quote": "A wrote B.", "supports": "passage"},
                          {"source_id": "reference", "quote": "A wrote B.", "supports": "kg"}],
        }
        original = copy.deepcopy(judgment)
        result = validate_with_spans(judgment, item)
        self.assertEqual(judgment, original)
        self.assertEqual(result["citation_spans"][0]["source_quote"], "A\u00a0wrote B.")
        judgment["object_identity"] = "not_mentioned"
        with self.assertRaises(ValueError):
            validate_with_spans(judgment, item)


if __name__ == "__main__":
    unittest.main()
