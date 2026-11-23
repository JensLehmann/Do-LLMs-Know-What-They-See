import copy
import math
import unittest

from exposurelab.ledger import ExposureLedger
from exposurelab.metrics import auc, brier, expected_rating, normalized_log_probs, risk_coverage


class LedgerTests(unittest.TestCase):
    def record(self, index):
        return {"passage_id": f"p{index}", "mentions": ["s", "o"], "pair": "so", "fact": "sro"}

    def test_resume_matches_uninterrupted_delivery(self):
        one = ExposureLedger("source")
        one.commit(0, 0, 1, [self.record(0)])
        resumed = ExposureLedger.from_state(one.state_dict(), "source")
        one.commit(1, 1, 2, [self.record(1)])
        resumed.commit(1, 1, 2, [self.record(1)])
        self.assertEqual(one.state_dict(), resumed.state_dict())
        resumed.assert_complete({"entities": {"s": 2, "o": 2}, "pairs": {"so": 2},
                                 "facts": {"sro": 2}, "passages": 2})

    def test_duplicate_stale_and_different_data_are_rejected_atomically(self):
        ledger = ExposureLedger("source")
        ledger.commit(0, 0, 1, [self.record(0)])
        before = copy.deepcopy(ledger.state_dict())
        with self.assertRaises(ValueError):
            ledger.commit(1, 1, 2, [self.record(0)])
        self.assertEqual(ledger.state_dict(), before)
        with self.assertRaises(ValueError):
            ledger.commit(0, 0, 1, [self.record(1)])
        with self.assertRaises(ValueError):
            ExposureLedger.from_state(before, "different")

    def test_padding_and_zero_exposure_are_not_synthetic_presentations(self):
        ledger = ExposureLedger("source")
        ledger.commit(0, 0, 8, [])
        ledger.assert_complete({"entities": {}, "pairs": {}, "facts": {"unseen": 0}, "passages": 0})


class MetricTests(unittest.TestCase):
    def test_known_auc_including_ties(self):
        self.assertEqual(auc([0, 1], [.1, .9]), 1)
        self.assertEqual(auc([0, 1], [.9, .1]), 0)
        self.assertEqual(auc([0, 1], [.5, .5]), .5)
        self.assertEqual(auc([0, 0, 1, 1], [.1, .4, .35, .8]), .75)

    def test_option_mass_and_rating(self):
        probs, mass = normalized_log_probs({"A": math.log(.1), "B": math.log(.3)})
        self.assertAlmostEqual(mass, .4)
        self.assertAlmostEqual(probs["B"], .75)
        self.assertAlmostEqual(expected_rating(probs, {"A": 0, "B": 1}), .75)
        with self.assertRaises(ValueError):
            expected_rating({"A": .4}, {"A": 1})

    def test_brier_and_tie_aware_risk(self):
        self.assertEqual(brier([0, 1], [0, 1]), 0)
        self.assertEqual(brier([0, 1], [.5, .5]), .25)
        curve = risk_coverage([True, False, True], [.9, .9, .1])
        self.assertEqual(len(curve), 2)
        self.assertAlmostEqual(curve[0]["coverage"], 2 / 3)
        self.assertEqual(curve[0]["risk"], .5)


if __name__ == "__main__":
    unittest.main()
