import unittest

from analysis.crossed_intervals import crossed_interval, factorial_coefficients
from analysis.scalar_calibration import effect_code, linear_weights, observations
from exposurelab.design import Design
from exposurelab.io import read_json
from pathlib import Path


class ScalarCalibrationTest(unittest.TestCase):
    def test_linear_resampler_matches_original(self):
        import numpy as np

        design = Design.from_dict(read_json(Path("configs/pilot.json")))
        rows = observations(design, 6)
        contrast = factorial_coefficients()["fact"]
        for i, row in enumerate(rows):
            row["value"] = .25 + (i % 17) / 50 + row["run"] / 100
        reference = crossed_interval(rows, contrast, draws=100, seed=19)
        weights, per_run, _, _ = linear_weights(rows, contrast, 100, 19)
        values = np.array([row["value"] for row in rows])
        np.testing.assert_allclose(np.quantile(weights @ values, [.025, .975]),
                                   reference["crossed_percentile_95"], atol=1e-12)
        self.assertAlmostEqual(float((per_run @ values).mean()), reference["estimate"])

    def test_effect_coding_recovers_each_contrast(self):
        import numpy as np

        design = Design.from_dict(read_json(Path("configs/pilot.json")))
        rows = observations(design, 6)
        for name in ("entity", "fact", "interaction"):
            weights, per_run, _, _ = linear_weights(rows, factorial_coefficients()[name], 100, 23)
            values = np.array([.5 + .07 * effect_code(row["cell"], design, name) for row in rows])
            np.testing.assert_allclose(per_run @ values, .07, atol=1e-12)
            np.testing.assert_allclose(weights @ values, .07, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
