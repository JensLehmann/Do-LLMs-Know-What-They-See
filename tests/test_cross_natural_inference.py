from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from analysis.cross_natural_inference import write_cache, load_cache, _initialize, _draw
from tests.test_natural_models import example


class CrossNaturalInferenceTest(unittest.TestCase):
    def test_worker_uses_own_labels_and_preserves_other_model_if_one_fails(self):
        units, feature, _ = example()
        feature["complete_sha256"] = "fixture"
        bad = deepcopy(units)
        for u in bad:
            u["detected_affirmative_evidence"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache"
            write_cache(path, {"a_bad": bad, "b_good": units}, {"a_bad": feature, "b_good": feature})
            loaded, panels = load_cache(path, verify=True)
            self.assertEqual(sum(u["detected_affirmative_evidence"] for u in loaded["a_bad"]), 0)
            self.assertFalse(panels["b_good"]["feature"]["matrices"]["assertion", 0].flags.writeable)
            _initialize(path, 2026102817)
            row = _draw(0)
            self.assertEqual(set(row["failures"]), {"a_bad"})
            self.assertGreater(row["metrics"]["b_good/readout/auc/assertion_probe"], .9)
            self.assertFalse(any(k.startswith("a_bad/") for k in row["metrics"]))

    def test_different_block_frame_or_changed_cache_is_rejected(self):
        units, feature, _ = example()
        feature["complete_sha256"] = "fixture"
        changed = deepcopy(units)
        changed[0]["block_id"] = "different"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache"
            with self.assertRaises(ValueError):
                write_cache(path, {"a": units, "b": changed}, {"a": feature, "b": feature})
            other = Path(tmp) / "valid"
            write_cache(other, {"a": units}, {"a": feature})
            with (other / "a-units.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                load_cache(other, verify=True)


if __name__ == "__main__":
    unittest.main()
