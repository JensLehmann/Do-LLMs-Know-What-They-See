import unittest

from analysis.auc_intervals import paired_auc_interval, weighted_auc


class PairedAucTest(unittest.TestCase):
    def test_weighted_ties_and_replication(self):
        self.assertEqual(weighted_auc([0, 1], [1, 1], [5, 7]), .5)
        self.assertEqual(weighted_auc([0, 1], [0, 1], [5, 7]), 1)
        self.assertEqual(weighted_auc([0, 1], [1, 0], [5, 7]), 0)
        weighted = weighted_auc([0, 0, 1], [.2, .7, .5], [2, 1, 3])
        expanded = weighted_auc([0, 0, 0, 1, 1, 1], [.2, .2, .7, .5, .5, .5], [1] * 6)
        self.assertAlmostEqual(weighted, expanded)

    def fixture(self, n_runs):
        rows, expected = [], {}
        strata = {f"u{i}": ("r", int(i >= 4)) for i in range(8)}
        scores = [.1, .3, .5, .8, .2, .4, .6, .9]
        for run in range(n_runs):
            expected[run] = {}
            for i in range(8):
                label = int(i >= 4)
                expected[run][f"u{i}"] = (label, 64)
                rows.append({"run": run, "unit_id": f"u{i}", "label": label, "entity_dose": 64,
                             "scores": {"probe": scores[i], "verbal": .5, "perfect": label}})
        return rows, expected, strata

    def test_shared_item_uncertainty_does_not_vanish_with_duplicated_runs(self):
        two = paired_auc_interval(*self.fixture(2), "probe", "verbal", draws=300)
        four = paired_auc_interval(*self.fixture(4), "probe", "verbal", draws=300)
        self.assertGreater(two["crossed_percentile_95"][1] - two["crossed_percentile_95"][0], .1)
        self.assertEqual(two["crossed_percentile_95"], four["crossed_percentile_95"])
        perfect = paired_auc_interval(*self.fixture(2), "perfect", "verbal", draws=100)
        self.assertEqual(perfect["estimate"], .5)
        self.assertEqual(perfect["crossed_percentile_95"], [.5, .5])

    def test_missing_units_and_duplicates_are_rejected(self):
        rows, expected, strata = self.fixture(2)
        with self.assertRaises(ValueError):
            paired_auc_interval(rows[:-1], expected, strata, "probe", "verbal", draws=100)
        with self.assertRaises(ValueError):
            paired_auc_interval(rows + [rows[0]], expected, strata, "probe", "verbal", draws=100)


if __name__ == "__main__":
    unittest.main()
