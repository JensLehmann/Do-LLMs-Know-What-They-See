import unittest

from analysis.pair_calibration_v2 import intervals


class IntervalCandidateTest(unittest.TestCase):
    def test_finite_run_width_and_translation(self):
        import numpy as np
        from scipy.stats import t

        values = np.array([[.1, .2, .6]])
        per_run = np.eye(3)
        weights = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1/3, 1/3, 1/3]])
        point, bounds = intervals(values, weights, per_run)
        shifted_point, shifted = intervals(values + .25, weights, per_run)
        expected_se = (values @ weights.T).std(ddof=1) * (3/2) ** .5
        expected_half_width = t.ppf(.975, 2) * expected_se
        np.testing.assert_allclose(bounds["corrected_bootstrap_t_95"],
                                   [[point[0] - expected_half_width, point[0] + expected_half_width]])
        np.testing.assert_allclose(shifted_point, point + .25)
        for key in bounds:
            np.testing.assert_allclose(shifted[key], bounds[key] + .25)

    def test_constant_measurements_have_no_artificial_variation(self):
        import numpy as np

        point, bounds = intervals(np.full((2, 3), .5), np.eye(3), np.eye(3))
        np.testing.assert_allclose(point, .5)
        for interval in bounds.values():
            np.testing.assert_allclose(interval, .5)


if __name__ == "__main__":
    unittest.main()
