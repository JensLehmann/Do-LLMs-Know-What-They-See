import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis.donor_text import load_tagger, sentence_exclusion, source_exclusion
from exposurelab.io import file_digest


class DonorTextTest(unittest.TestCase):
    def test_abbreviations_do_not_become_sentence_endings(self):
        finite = lambda text: [("was", "VBD")]
        for text in ("The planning was done by Chr .", "The file came from Dept."):
            self.assertEqual(sentence_exclusion(text, finite),
                             "ambiguous_capitalized_abbreviation_ending")
        self.assertIsNone(sentence_exclusion("Several visitors entered the museum .", finite))

    def test_finite_clause_guard_rejects_cast_lists_and_participles(self):
        for tags in ([("Rizzo", "VB"), ("Mayor", "NNP")],
                     [("Having", "VBG"), ("walked", "VBN")]):
            self.assertEqual(sentence_exclusion("A sufficiently long sentence .", lambda _: tags),
                             "no_finite_verb_tag")
        for pos in ("VBD", "VBP", "VBZ", "MD"):
            self.assertIsNone(sentence_exclusion(
                "A sufficiently long sentence .", lambda _: [("word", pos)]))

    def test_quotation_filter_applies_to_source_context(self):
        for mark in ('"', "“", "”", "„", "«", "»"):
            self.assertEqual(source_exclusion("Context containing " + mark + " quoted speech."),
                             "quoted_source_document")
        self.assertIsNone(source_exclusion("The author's ordinary account contains no quotation."))

    def test_pinned_loader_fails_before_import_for_changed_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resource = root / "taggers/averaged_perceptron_tagger_eng"
            resource.mkdir(parents=True)
            hashes = {}
            for part in ("weights", "classes", "tagdict"):
                path = resource / f"averaged_perceptron_tagger_eng.{part}.json"
                path.write_text("{}")
                hashes[str(path.relative_to(root))] = file_digest(path)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "status": "pinned_json_tagger_resource", "files_sha256": hashes,
                "nltk_version": "3.9.2",
            }))
            sha = file_digest(manifest)
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                load_tagger(root, "incorrect")
            with patch("analysis.donor_text.version", return_value="different"):
                with self.assertRaisesRegex(ValueError, "NLTK differs"):
                    load_tagger(root, sha)
            path.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "resource changed"):
                load_tagger(root, sha)


if __name__ == "__main__":
    unittest.main()
