import unittest

from analysis.instrument_queue import ready


class InstrumentQueueTest(unittest.TestCase):
    def test_no_gpu_work_until_matrix_exits_with_all_models(self):
        done = {"status": "scalar_measurements_complete",
                "runs": [{"name": f"run-{i:02d}"} for i in range(6)] +
                        [{"name": "background"}]}
        self.assertFalse(ready("running", {}, True))
        self.assertFalse(ready("scalar_measurements_complete", done, True))
        self.assertTrue(ready("scalar_measurements_complete", done, False))
        with self.assertRaises(RuntimeError):
            ready("stopped_before_completion", {}, False)
        with self.assertRaises(RuntimeError):
            ready("scalar_measurements_complete", {}, False)
        with self.assertRaises(RuntimeError):
            ready("scalar_measurements_complete", {**done, "runs": done["runs"][:-1]}, False)


if __name__ == "__main__":
    unittest.main()
