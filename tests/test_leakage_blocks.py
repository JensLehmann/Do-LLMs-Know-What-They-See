import unittest

from natural.leakage_blocks import build_blocks


class LeakageBlockTests(unittest.TestCase):
    def test_alternative_answers_and_cross_graph_aliases_propagate(self):
        rows = [
            {"candidate_id": "db-dev", "entity_ids": ["db:work", "db:author"]},
            {"candidate_id": "wd-pair", "entity_ids": ["wd:work", "wd:a1", "wd:a2"]},
            {"candidate_id": "wd-another", "entity_ids": ["wd:other", "wd:a2"]},
            {"candidate_id": "independent", "entity_ids": ["wd:new", "wd:new-a"]},
        ]
        names = {
            "db:work": ["Old work"], "db:author": ["Ann\u00a0Smith"],
            "wd:work": ["Other work"], "wd:a1": ["ann smith"], "wd:a2": ["B. Jones"],
            "wd:other": ["Third work"], "wd:new": ["Unrelated"], "wd:new-a": ["C. Doe"],
        }
        report = build_blocks(rows, names, {"db-dev"})
        self.assertEqual(report["excluded_connected_candidate_ids"],
                         ["db-dev", "wd-another", "wd-pair"])
        self.assertNotEqual(report["candidate_blocks"]["independent"],
                            report["candidate_blocks"]["db-dev"])

    def test_missing_names_are_not_certified_independent(self):
        rows = [{"candidate_id": "new", "entity_ids": ["a", "b"]}]
        report = build_blocks(rows, {"a": ["Name"]}, set())
        self.assertEqual(report["missing_alias_entities"], ["b"])
        self.assertEqual(report["candidates_with_missing_alias_metadata"], ["new"])

    def test_order_independent_blocks_do_not_rewrite_entity_identifiers(self):
        rows = [{"candidate_id": "a", "entity_ids": ["source1:x", "source1:y"]},
                {"candidate_id": "b", "entity_ids": ["source2:p", "source2:q"]}]
        names = {"source1:x": ["Shared"], "source1:y": ["Y"],
                 "source2:p": ["shared"], "source2:q": ["Q"]}
        first = build_blocks(rows, names, {"a"})
        second = build_blocks(list(reversed(rows)), names, {"a"})
        self.assertEqual(first, second)
        self.assertEqual(rows[1]["entity_ids"], ["source2:p", "source2:q"])

    def test_unknown_development_or_duplicate_candidates_fail(self):
        rows = [{"candidate_id": "a", "entity_ids": ["x"]}]
        with self.assertRaises(ValueError):
            build_blocks(rows, {}, {"missing"})
        with self.assertRaises(ValueError):
            build_blocks(rows + rows, {}, set())


if __name__ == "__main__":
    unittest.main()
