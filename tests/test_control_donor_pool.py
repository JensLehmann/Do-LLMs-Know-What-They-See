import unittest

from analysis.control_donor_pool import DonorPool, SOURCE_FILTER, required_donors
from analysis.donor_text import TEXT_FILTER
from exposurelab.io import digest


class FakeTokenizer:
    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [sum(map(ord, word)) for word in text.split()]


class FakeAuditor:
    def inspect(self, text):
        return (["fictional"] if "FictionalName" in text else [], None)


class DonorPoolTest(unittest.TestCase):
    source = {"repository": "fixed/source", "revision": "a" * 40}
    sentence = "Several visitors entered the old museum ."

    def row(self, text=None, index=1):
        text = text or (" " + self.sentence) * 6
        return {"kind": "prose", "text": text, "text_sha256": digest(text),
                "source": self.source["repository"], "revision": self.source["revision"],
                "source_id": str(index), "shuffled_stream_index": index}

    def pool(self, budget=1000, source_filter=None):
        return DonorPool(FakeTokenizer(), {8: 129}, 128, budget, FakeAuditor(),
                         ["Protected control prompt"], self.source, set(), source_filter)

    def test_reuse_target_rounds_up_and_rejects_invalid_demands(self):
        self.assertEqual(required_donors({8: 129, 9: 256}, 128), {8: 2, 9: 2})
        for demand, cap in [({}, 1), ({8: 0}, 1), ({1: 5}, 1), ({8: 5}, 0)]:
            with self.assertRaises(ValueError):
                required_donors(demand, cap)

    def test_offsets_deduplication_and_hard_source_budget(self):
        pool, row = self.pool(), self.row()
        self.assertTrue(pool.add_document(row, {"test": 1}))
        self.assertEqual(pool.available[8], 1)
        self.assertFalse(pool.sufficient())
        before = pool.source_tokens
        self.assertTrue(pool.add_document(row, {"test": 2}))
        self.assertEqual(pool.source_tokens, before)
        donor = pool.donors[0]
        p = donor["provenance"]
        self.assertEqual(row["text"][p["start_character"]:p["end_character"]], donor["text"])
        self.assertEqual(donor["token_ids"][-1], 99)
        tiny = self.pool(budget=10)
        self.assertFalse(tiny.add_document(row, {}))
        self.assertEqual(tiny.source_tokens, 0)
        self.assertEqual(tiny.documents, [])

    def test_token_equivalent_sentences_do_not_inflate_available_donors(self):
        pool = self.pool()
        pool.add_document(self.row(), {})
        pool.add_document(self.row((" " + self.sentence.replace("visitors", "visitors  ")) * 6, 2), {})
        self.assertEqual(pool.available[8], 1)
        self.assertGreater(pool.exclusions["duplicate_sentence_tokens"], 0)

    def test_provenance_and_exposure_exclusions_fail_closed(self):
        for changed in [{"revision": "b" * 40}, {"source": "other/source"},
                        {"text_sha256": "incorrect"}, {"token_count": 1}]:
            with self.assertRaises(ValueError):
                self.pool().add_document({**self.row(), **changed}, {})
        pool = self.pool()
        for forbidden in ["FictionalName", "Protected control prompt", "training data"]:
            pool.add_document(self.row(("The sentence contains " + forbidden + " . ") * 12), {})
        self.assertEqual(pool.documents, [])
        self.assertEqual(set(pool.exclusions),
                         {"experimental_entity", "control_prompt", "training_memory_supervision"})

    def test_bibliographic_paragraphs_are_removed_before_sentence_selection(self):
        for marker in ("ISBN 978-0-123", "ISSN 1234-5678", "LCCN 123456",
                       "OCLC 123456", "doi:10.1234/example", "10 . 12345 / example"):
            pool = self.pool(source_filter=SOURCE_FILTER)
            text = self.row()["text"] + " A Book Title About Museums . " + marker
            self.assertTrue(pool.add_document(self.row(text), {}))
            self.assertEqual(pool.documents, [])
            self.assertEqual(pool.donors, [])
            self.assertEqual(pool.source_tokens, 0)
            self.assertEqual(pool.exclusions["bibliographic_source_document"], 1)

    def test_source_filter_preserves_ordinary_prose_and_is_versioned(self):
        pool = self.pool(source_filter=SOURCE_FILTER)
        pool.add_document(self.row(), {})
        self.assertEqual(pool.available[8], 1)
        # Old, pinned runs retain their behavior when no filter is requested.
        historical = self.pool()
        historical.add_document(self.row(self.row()["text"] + " ISBN 978-0-123"), {})
        self.assertEqual(historical.available[8], 1)
        with self.assertRaisesRegex(ValueError, "Unknown source-document filter"):
            self.pool(source_filter="unrecorded")

    def test_text_guard_filters_before_accepting_donors(self):
        def pool(tag):
            return DonorPool(FakeTokenizer(), {8: 129}, 128, 1000, FakeAuditor(),
                             [], self.source, set(), SOURCE_FILTER, TEXT_FILTER, tag)
        ordinary = pool(lambda _: [("entered", "VBD")])
        ordinary.add_document(self.row(), {})
        self.assertEqual(ordinary.available[8], 1)
        quoted = pool(lambda _: [("entered", "VBD")])
        quoted.add_document(self.row(self.row()["text"] + ' He said "something".'), {})
        self.assertEqual(quoted.source_tokens, 0)
        self.assertEqual(quoted.exclusions["quoted_source_document"], 1)
        fragment = pool(lambda _: [("walked", "VBN")])
        fragment.add_document(self.row(), {})
        self.assertEqual(fragment.available[8], 0)
        self.assertEqual(fragment.exclusions["no_finite_verb_tag"], 1)


if __name__ == "__main__":
    unittest.main()
