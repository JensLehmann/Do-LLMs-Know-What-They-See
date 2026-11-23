import unittest

from analysis.alias_window_report import CONDITIONS
from analysis.alias_window_semantics import semantic_summary


class AliasWindowSemanticsTest(unittest.TestCase):
    def fixture(self):
        sample = [{"candidate_id": "c", "relation": "author", "inclusion_probability": .5,
                   "relation_sample_size": 1, "relation_population": 2}]
        conditions = [{"candidate_id": "c", "condition": c,
                       "sampled_pointer_pairs": int(c == "labels-distance-100")} for c in CONDITIONS]
        memberships = [{"candidate_id": "c", "condition": "labels-distance-100",
                        "pair_id": "pair", "requested_window_tokens": width,
                        "candidate_inclusion_probability": .5,
                        "conditional_pointer_inclusion_probability": 1.,
                        "availability": "retrieved", "audit_id": str(width),
                        "window_comparison": {"nested": True}} for width in (1024, 10000)]
        annotations = [{"audit_id": str(width), "judgment": {"passage_evidence": {"label": label}}}
                       for width, label in ((1024, "no_claim"), (10000, "uncertain"))]
        return sample, conditions, memberships, annotations

    def test_ambiguous_window_has_upper_bound_but_no_forced_positive(self):
        report = semantic_summary(*self.fixture(), draws=10)
        wide = report["cells"]["labels-distance-100/window_10000"]
        self.assertEqual(wide["candidates_with_assertion"], 0)
        self.assertEqual(wide["additional_uncertain_candidates"], 1)
        pointer = report["results"]["labels-distance-100/wide_minus_narrow/assertion_change_on_resolved_nested_pairs"]
        self.assertEqual(pointer["undefined_draws"], 10)
        self.assertIsNone(pointer["normal_95"])

    def test_missing_annotation_or_duplicate_membership_is_rejected(self):
        sample, conditions, memberships, annotations = self.fixture()
        with self.assertRaises(ValueError):
            semantic_summary(sample, conditions, memberships, annotations[:1], draws=10)
        with self.assertRaises(ValueError):
            semantic_summary(sample, conditions, memberships + memberships[:1], annotations, draws=10)


if __name__ == "__main__":
    unittest.main()
