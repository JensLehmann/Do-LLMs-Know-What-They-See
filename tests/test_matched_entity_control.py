import copy
import unittest

from analysis.matched_entity_control import (
    propose_names, rename_document, replace_matched_pack, token_profile,
)
from exposurelab.packing import pack_documents


def characters(text):
    return [ord(char) for char in text]


class MatchedEntityControlTest(unittest.TestCase):
    def test_proposal_excludes_original_and_forbidden_stems(self):
        candidates = iter(["Alice Brown", "Carol Smith", "Diane Jones"])
        mapping, attempts = propose_names(
            [{"name": "Alice Brown", "kind": "person"}], characters,
            lambda kind: next(candidates), forbidden_names=["Carol Smith Award"])
        self.assertEqual(mapping, {"Alice Brown": "Diane Jones"})
        self.assertEqual(attempts, {"Alice Brown": 3})
        self.assertEqual(token_profile("Alice Brown", characters),
                         token_profile("Diane Jones", characters))

    def test_proposal_has_a_finite_failure_bound(self):
        with self.assertRaisesRegex(ValueError, "attempt bound"):
            propose_names([{"name": "Alice Brown", "kind": "person"}], characters,
                          lambda kind: "No Match", maximum_attempts_per_name=2)

    def test_document_renaming_preserves_surrounding_text_and_tokens(self):
        text = "<chat>Alice Brown was born in Paris City.</chat>"
        mapping = {"Alice Brown": "Diane Jones", "Paris City": "Milan City"}
        result = rename_document(text, mapping, list(mapping), characters, 0)
        self.assertEqual(result["text"], "<chat>Diane Jones was born in Milan City.</chat>")
        self.assertEqual(len(result["token_ids"]), len(result["original_token_ids"]))
        self.assertEqual(result["token_ids"][-1], 0)

    def test_mentions_and_full_document_lengths_must_match(self):
        mapping = {"Alice Brown": "Diane Jones"}
        for text, mentions in [("Alice Brownstone.", ["Alice Brown"]),
                               ("Alice Brown met Alice Brown.", ["Alice Brown"]),
                               ("Alice Brown.", [])]:
            with self.assertRaises(ValueError):
                rename_document(text, mapping, mentions, characters, 0)
        with self.assertRaisesRegex(ValueError, "token length"):
            rename_document("Alice Brown.", {"Alice Brown": "Someone Else"},
                            ["Alice Brown"], characters, 0)

    def test_equal_total_length_does_not_excuse_moved_chat_delimiters(self):
        def encode(text):
            return [1, 0, 2, 3] if text.startswith("Alice") else [1, 2, 0, 3]
        with self.assertRaisesRegex(ValueError, "delimiter"):
            rename_document("Alice Brown", {"Alice Brown": "Diane Jones"},
                            ["Alice Brown"], encode, 0)
        def separate_chat_end(text):
            return [1, 7, 2, 3] if text.startswith("Alice") else [1, 2, 7, 3]
        with self.assertRaisesRegex(ValueError, "delimiter"):
            rename_document("Alice Brown", {"Alice Brown": "Diane Jones"},
                            ["Alice Brown"], separate_chat_end, 0,
                            special_token_ids=[0, 7])

    def test_replay_and_masks_are_unchanged_and_repeated_text_reuses_its_mapping(self):
        original = (10, 11, 99)
        pack = next(pack_documents([
            {"token_ids": list(original), "record": {"passage_id": "p1"}},
            {"token_ids": [20, 21, 99], "record": None},
            {"token_ids": list(original), "record": {"passage_id": "p2"}},
        ], 16, 0))
        before = copy.deepcopy(pack)
        changed, replacements, retained = replace_matched_pack(
            pack, {"p1": original, "p2": original},
            {original: {"donor_id": "renamed", "token_ids": (30, 31, 99)}})
        self.assertEqual(pack, before)
        self.assertEqual(changed["input_ids"][:9], [30, 31, 99, 20, 21, 99, 30, 31, 99])
        self.assertEqual(changed["labels"][:9], [-100, 31, 99, -100, 21, 99, -100, 31, 99])
        self.assertEqual([row["donor_id"] for row in replacements], ["renamed", "renamed"])
        self.assertEqual(changed["records"], [])
        self.assertEqual(retained, 1)


if __name__ == "__main__":
    unittest.main()
