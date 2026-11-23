import unittest

from analysis.matched_entity_control import token_profile
from analysis.matched_name_pool import propose_indexed_names


def characters(text):
    return [ord(char) for char in text]


class IndexedNameTests(unittest.TestCase):
    def test_finite_vocabulary_handles_rare_profiles_and_excludes_all_stems(self):
        entities = [{"name": "Alice Brown", "kind": "person"},
                    {"name": "Carol Brown City", "kind": "city"}]
        words = ["Alice", "Brown", "Carol", "Diane", "Jones", "Al"]
        mapping, records = propose_indexed_names(
            entities, characters, words, {"person": "", "city": " City"}, seed=1,
            forbidden_names=["Diane Jones Award"])
        self.assertEqual(len(mapping), 2)
        self.assertEqual(mapping, propose_indexed_names(
            entities, characters, list(reversed(words)), {"person": "", "city": " City"}, seed=1,
            forbidden_names=["Diane Jones Award"])[0])
        stems = {" ".join(name.split()[:2]) for name in mapping.values()}
        self.assertFalse(stems & {"Alice Brown", "Carol Brown", "Diane Jones"})
        self.assertEqual(len(stems), 2)
        for old, new in mapping.items():
            self.assertEqual(token_profile(old, characters), token_profile(new, characters))
            self.assertGreater(records[old]["eligible_component_pairs"], 0)

    def test_component_matching_does_not_excuse_cross_word_token_merges(self):
        def merging(text):
            tokens = characters(text)
            return tokens[:-1] if "Diane Jones" in text or "Jones Diane" in text else tokens
        with self.assertRaisesRegex(ValueError, "exact complete-name match"):
            propose_indexed_names(
                [{"name": "Alice Brown", "kind": "person"}], merging,
                ["Diane", "Jones"], {"person": ""}, seed=1,
                forbidden_names=["Diane Diane", "Jones Jones"])

    def test_exhausted_and_unavailable_profiles_stop(self):
        with self.assertRaisesRegex(ValueError, "component-profile"):
            propose_indexed_names([{"name": "Alice Brown", "kind": "person"}],
                                  characters, ["Al"], {"person": ""}, seed=1)
        with self.assertRaisesRegex(ValueError, "pair-check bound"):
            propose_indexed_names([{"name": "Alice Alice", "kind": "person"}],
                                  characters, ["Alice"], {"person": ""}, seed=1)
        with self.assertRaises(ValueError):
            propose_indexed_names([{"name": "Alice Brown", "kind": "person"}],
                                  characters, ["Alice"], {"person": ""}, seed=1,
                                  maximum_pair_checks=True)


if __name__ == "__main__":
    unittest.main()
