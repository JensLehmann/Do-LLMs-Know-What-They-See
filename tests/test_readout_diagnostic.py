import importlib.util
import unittest

from analysis.readout_diagnostic import select_readout


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Readout dependencies are on the model host")
class ReadoutSelectionTest(unittest.TestCase):
    def test_known_signal_wording_transfer_and_no_test_label_selection(self):
        import numpy as np
        labels = np.tile([0, 1], 12)
        splits = np.repeat(["train", "validation", "test"], 8)
        usable = np.ones(24, dtype=bool)
        signal = (labels * 2 - 1).reshape(-1, 1).astype(float)
        null = np.zeros((24, 1))
        variants = [("null", null, null), ("signal", signal, -signal)]
        report, _, _ = select_readout(variants, labels, splits, usable)
        self.assertEqual(report["selected_variant"], "signal")
        self.assertEqual(report["test_auc"], 1)
        self.assertEqual(report["wording_transfer_test_auc"], 0)
        changed = labels.copy()
        changed[splits == "test"] = 1 - changed[splits == "test"]
        second, _, _ = select_readout(variants, changed, splits, usable)
        self.assertEqual(report["selected_variant"], second["selected_variant"])
        self.assertEqual(report["C"], second["C"])
        self.assertEqual(second["test_auc"], 0)
        self.assertEqual(report["train_units"], 8)

    def test_test_relation_filter_does_not_change_training_selection(self):
        import numpy as np
        labels = np.tile([0, 1], 12)
        splits = np.repeat(["train", "validation", "test"], 8)
        x = labels.reshape(-1, 1).astype(float)
        mask = np.zeros(24, dtype=bool)
        mask[-2:] = True
        report, _, _ = select_readout([("signal", x, x)], labels, splits,
                                      np.ones(24, dtype=bool), test_mask=mask)
        self.assertEqual(report["test_units"], 2)
        self.assertEqual(report["train_units"], 8)
        self.assertEqual(report["validation_units"], 8)


if __name__ == "__main__":
    unittest.main()
