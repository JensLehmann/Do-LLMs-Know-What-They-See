import unittest

from analysis.alias_window_report import CONDITIONS, retrieval_summary


def fixture():
    sample = [
        {"candidate_id": "a", "relation": "r1", "relation_population": 100,
         "relation_sample_size": 1, "inclusion_probability": .01},
        {"candidate_id": "b", "relation": "r2", "relation_population": 10,
         "relation_sample_size": 1, "inclusion_probability": .1},
    ]
    rows = []
    for item in sample:
        for condition in CONDITIONS:
            count = int(item["candidate_id"] == "a")
            rows.append({
                "candidate_id": item["candidate_id"], "relation": item["relation"], "condition": condition,
                "candidate_inclusion_probability": item["inclusion_probability"],
                "returned_pointer_count": count, "approx": False, "complete_frame_by_api": True,
                "exact_union_pointer_count": count, "sampled_pointer_pairs": count,
                "verified_nested_pairs": count, "window_availability": {"retrieved": 2 * count},
                "full_document_windows": count,
            })
    return sample, rows


class AliasWindowReportTests(unittest.TestCase):
    def test_frame_weights_and_paired_bootstrap_are_preserved(self):
        sample, rows = fixture()
        report = retrieval_summary(sample, rows, draws=20, seed=7)
        statistic = report["weighted_statistics"]["labels-distance-100/any_returned_pointer"]
        self.assertAlmostEqual(statistic["estimate"], 100 / 110)
        contrast = report["weighted_statistics"]["aliases_minus_labels_distance_100/any_returned_pointer_change"]
        self.assertEqual(contrast["estimate"], 0)
        self.assertEqual(contrast["percentile_95"], [0, 0])
        self.assertEqual(report["metadata_frame_size"], 110)

    def test_approximate_pair_is_excluded_only_from_complete_frame_contrast(self):
        sample, rows = fixture()
        row = next(r for r in rows if r["candidate_id"] == "a" and r["condition"] == "aliases-distance-100")
        row.update(approx=True, complete_frame_by_api=False, exact_union_pointer_count=None,
                   returned_pointer_count=2)
        report = retrieval_summary(sample, rows, draws=20, seed=7)
        pair = report["paired_contrasts"]["aliases_minus_labels_distance_100"]
        self.assertEqual(pair["candidate_pairs"], 2)
        self.assertEqual(pair["api_complete_candidate_pairs"], 1)
        self.assertEqual(report["weighted_statistics"][
            "aliases_minus_labels_distance_100/pointer_count_change_on_api_complete_pairs"]["estimate"], 0)

    def test_missing_condition_or_inconsistent_stratum_is_rejected(self):
        sample, rows = fixture()
        with self.assertRaises(ValueError):
            retrieval_summary(sample, rows[:-1], draws=20)
        sample[0]["relation_sample_size"] = 2
        with self.assertRaises(ValueError):
            retrieval_summary(sample, rows, draws=20)


if __name__ == "__main__":
    unittest.main()
