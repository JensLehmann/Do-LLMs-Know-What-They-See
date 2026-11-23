import importlib.util
import unittest

from analysis.parallel_refit import paired_refit_intervals_parallel
from analysis.refit_auc import paired_refit_intervals


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Requires numerical-analysis dependencies.")
class ParallelRefitTests(unittest.TestCase):
    def fixture(self):
        import numpy as np
        rng = np.random.default_rng(42)
        ids = [f"u{i}" for i in range(36)]
        labels = np.tile([0, 1], 18)
        splits = np.repeat(["train", "validation", "test"], 12)
        strata = {uid: int(label) for uid, label in zip(ids, labels)}
        panels = {}
        for run in range(3):
            x = rng.normal(size=(36, 3)).astype(np.float32)
            x[:, 0] += labels * .7
            panels[run] = {
                "unit_ids": ids, "labels": labels, "splits": splits,
                "usable": np.ones(36, dtype=bool),
                "methods": {"a": [("full", x), ("narrow", x[:, :1])],
                            "b": [("noise", x[:, 1:])]},
            }
        return panels, strata

    def test_parallel_draws_exactly_match_serial_fits_selection_and_order(self):
        panels, strata = self.fixture()
        serial = paired_refit_intervals(
            panels, strata, [("a", "b")], draws=8, seed=19, regularization=(.01, .1))
        parallel = paired_refit_intervals_parallel(
            panels, strata, [("a", "b")], draws=8, seed=19, regularization=(.01, .1),
            workers=2, start_method="spawn")
        for key in ("results", "original_fits", "selection_counts", "model_fits",
                    "draws", "seed", "runs", "unit_bundles"):
            self.assertEqual(serial[key], parallel[key], key)
        self.assertTrue(panels[0]["methods"]["a"][0][1].flags.writeable)

    def test_failed_draw_aborts_instead_of_returning_successful_subset(self):
        import numpy as np
        ids = [f"u{i}" for i in range(6)]
        labels = np.tile([0, 1], 3)
        panel = {
            "unit_ids": ids, "labels": labels,
            "splits": np.repeat(["train", "validation", "test"], 2),
            "usable": np.ones(6, dtype=bool),
            "methods": {"a": [("x", labels[:, None].astype(float))],
                        "b": [("x", labels[:, None].astype(float))]},
        }
        events = []
        # Without class stratification, seed 0's first draw loses a training class.
        with self.assertRaisesRegex(ValueError, "both classes"):
            paired_refit_intervals_parallel(
                {0: panel, 1: panel}, {uid: 0 for uid in ids}, [("a", "b")],
                draws=5, seed=0, regularization=(.1,), workers=2,
                start_method="spawn", progress=events.append)
        self.assertEqual([event["phase"] for event in events], ["reference", "reference"])


if __name__ == "__main__":
    unittest.main()
