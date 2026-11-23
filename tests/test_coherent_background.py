import copy
import unittest

from analysis.coherent_background import document_spans, replace_pack, sentence_spans, verify_replay_text, text_hash
from exposurelab.io import digest
from exposurelab.packing import pack_documents


class CoherentBackgroundTest(unittest.TestCase):
    def setUp(self):
        self.pack = next(pack_documents([
            {"token_ids": [10, 11, 99], "record": {"passage_id": "p1"}},
            {"token_ids": [20, 21, 22, 99], "record": None},
            {"token_ids": [12, 13, 99], "record": {"passage_id": "p2"}},
        ], 16, 0))
        self.passages = {"p1": (10, 11, 99), "p2": (12, 13, 99)}
        self.choose = lambda length: {"donor_id": "d", "token_ids": [30, 31, 99]}

    def test_only_experimental_tokens_and_supervised_labels_change(self):
        before = copy.deepcopy(self.pack)
        result, replacements, retained = replace_pack(
            self.pack, self.passages, set(self.passages.values()), self.choose)
        self.assertEqual(self.pack, before)
        self.assertEqual(result["input_ids"][:10], [30, 31, 99, 20, 21, 22, 99, 30, 31, 99])
        self.assertEqual(result["labels"][:10], [-100, 31, 99, -100, 21, 22, 99, -100, 31, 99])
        self.assertEqual(result["records"], [])
        self.assertEqual([r["passage_id"] for r in replacements], ["p1", "p2"])
        self.assertEqual(retained, 1)
        for key in ("document_ids", "position_ids", "nonpadding_tokens"):
            self.assertEqual(result[key], before[key])

    def test_missing_or_reordered_records_and_wrong_length_fail(self):
        for records in ([], list(reversed(self.pack["records"])),
                        self.pack["records"] + [{"passage_id": "extra"}]):
            with self.assertRaises(ValueError):
                replace_pack({**self.pack, "records": records}, self.passages,
                             set(self.passages.values()), self.choose)
        with self.assertRaises(ValueError):
            replace_pack(self.pack, self.passages, set(self.passages.values()),
                         lambda length: {"donor_id": "bad", "token_ids": [30, 99]})

    def test_sentence_offsets_preserve_raw_replay_and_reject_fragments(self):
        text = "  A long sentence ends right here . Another complete sentence follows it !  "
        spans = list(sentence_spans(text))
        self.assertEqual(len(spans), 2)
        for start, end, sentence in spans:
            self.assertEqual(text[start:end], sentence)
        self.assertEqual(list(sentence_spans(" = Heading = ")), [])
        self.assertEqual(list(sentence_spans("These words have no terminal mark")), [])
        self.assertEqual(list(sentence_spans("Very short .")), [])
        self.assertEqual(list(sentence_spans("The next name was our Dr .")), [])

    def test_reused_document_ids_and_internal_padding_fail(self):
        for ids in ([0, 0, -1, 1], [0, 1, 0, -1]):
            with self.assertRaises(ValueError):
                list(document_spans({"document_ids": ids}))

    def test_replay_uses_the_original_canonical_json_hash_convention(self):
        text = 'A café with "quoted" text .'
        verify_replay_text({"text": text, "text_sha256": digest(text)})
        with self.assertRaises(ValueError):
            verify_replay_text({"text": text, "text_sha256": text_hash(text)})

    def test_abbreviations_do_not_split_clauses_and_dangling_quotes_are_rejected(self):
        examples = [
            "The U.S. Weather Bureau issued several storm warnings .",
            "The movie G.I. Joe was released several years later .",
            "The visitors met Dr . Smith at the station .",
        ]
        for text in examples:
            self.assertEqual([row[2] for row in sentence_spans(text)], [text])
        for text in ['" Watson adds that they believed very different things .',
                     "Several effects were reported , but the U.S.",
                     "The visitors found a door ( but could not enter ."]:
            self.assertEqual(list(sentence_spans(text)), [])


if __name__ == "__main__":
    unittest.main()
