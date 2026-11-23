from copy import deepcopy
import unittest
import numpy as np

from analysis.natural_partial_associations import partial_associations
from tests.test_natural_models import example


class PartialAssociationsTest(unittest.TestCase):
    def test_known_opposite_signs_survive_nuisance_fits(self):
        units, _, behavior = example()
        inverse = {k: 1 - behavior[k] for k in ("familiarity", "truth", "prospective")}
        result = partial_associations(units, {"positive": behavior, "negative": inverse})
        for target in ("familiarity", "truth", "prospective"):
            self.assertGreater(result["metrics"]["positive/" + target], .99)
            self.assertLess(result["metrics"]["negative/" + target], -.99)

    def test_test_responses_cannot_select_nuisance_regularization(self):
        units, _, behavior = example()
        before = partial_associations(units, {"model": behavior})
        changed = deepcopy(behavior)
        for target in ("familiarity", "truth", "prospective"):
            changed[target][-40:] = np.arange(40) / 40
        after = partial_associations(units, {"model": changed})
        self.assertEqual(before["selected_alphas"], after["selected_alphas"])


if __name__ == "__main__":
    unittest.main()
