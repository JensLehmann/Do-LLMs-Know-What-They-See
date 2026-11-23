from copy import deepcopy
import json
import unittest

from analysis.main_inference import IncompleteBootstrap
from analysis.secondary_predictive_cache import checkpoint_contributions, combine_contributions
from analysis.secondary_predictive_intervals import full_secondary_refit_intervals
from tests import test_secondary_predictive_intervals as fixture_module


class PredictiveCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = fixture_module.SecondaryPredictiveIntervalTests
        source.setUpClass()
        cls.design, cls.units, cls.checkpoints, cls.original, cls.layers = (
            source.design, source.units, source.checkpoints, source.original, source.layers)
        cls.reference = full_secondary_refit_intervals(
            cls.design, cls.units, cls.checkpoints, cls.original, cls.layers,
            draws=2, workers=2, maximum_seconds=120)
        cls.caches = {}
        for run in range(6):
            cache = checkpoint_contributions(
                cls.design, cls.units, run, cls.checkpoints[run], cls.original, cls.layers,
                expected_reference_report=cls.reference["reference_reports"][run],
                draws=2, workers=2, maximum_seconds=120)
            cls.caches[run] = json.loads(json.dumps(cache))

    def test_serialized_checkpoint_caches_reproduce_every_joint_result(self):
        result = combine_contributions(self.design, self.units, self.caches, draws=2)
        self.assertEqual(result["results"], self.reference["results"])
        self.assertEqual(result["selection_counts"], self.reference["selection_counts"])
        self.assertEqual(result["model_fits"], self.reference["model_fits"])
        self.assertEqual(result["metrics"], 66)
        self.assertTrue(all("results" not in cache for cache in self.caches.values()))

    def test_missing_checkpoint_or_required_draw_is_not_an_analysis(self):
        with self.assertRaises(IncompleteBootstrap):
            combine_contributions(self.design, self.units, {0: self.caches[0]}, draws=2)
        broken = deepcopy(self.caches)
        run = next(run for run in range(6) if broken[run]["contributions"])
        broken[run]["contributions"].pop()
        with self.assertRaises(IncompleteBootstrap):
            combine_contributions(self.design, self.units, broken, draws=2)

    def test_mismatched_plan_or_omitted_selection_stage_is_rejected(self):
        broken = deepcopy(self.caches)
        broken[0]["sampling_plan_sha256"] = "0" * 64
        with self.assertRaises(IncompleteBootstrap):
            combine_contributions(self.design, self.units, broken, draws=2)
        broken = deepcopy(self.caches)
        run = next(run for run in range(6) if broken[run]["contributions"])
        broken[run]["contributions"][0]["selections"].popitem()
        with self.assertRaisesRegex(IncompleteBootstrap, "selection stage"):
            combine_contributions(self.design, self.units, broken, draws=2)


if __name__ == "__main__":
    unittest.main()
