import random
import unittest
from unittest.mock import patch

from natural.candidates import SubjectSample
from exposurelab.io import stable_seed


class SubjectSamplingTest(unittest.TestCase):
    def test_order_invariance_and_no_subject_degree_weighting(self):
        triples = [(f"Q{i}", "P19", f"Q{100+j}") for i in range(1, 41)
                   for j in range(1, i + 1)]
        expected = sorted(range(1, 41),
                          key=lambda i: stable_seed(42, "subject", "P19", f"Q{i}"))[:5]
        baseline = None
        for seed in range(5):
            values = list(triples)
            random.Random(seed).shuffle(values)
            sample = SubjectSample({"P19": "birthplace"}, 5, 42)
            for row in values + values[:100]:
                sample.add(*row)
            rows = list(sample.rows())
            self.assertEqual({r["subject_id"] for r in rows}, {f"Q{i}" for i in expected})
            if baseline is None:
                baseline = rows
            self.assertEqual(rows, baseline)
            for row in rows:
                self.assertEqual(len(row["source_objects"]), int(row["subject_id"][1:]))

    def test_hash_collision_tie_break_is_deterministic(self):
        results = []
        with patch("natural.candidates.stable_seed", return_value=0):
            for order in ([9, 3, 12, 1], [1, 12, 3, 9]):
                sample = SubjectSample({"P19": "birthplace"}, 2, 42)
                for i in order:
                    sample.add(f"Q{i}", "P19", "Q100")
                results.append(list(sample.rows()))
        self.assertEqual(results[0], results[1])
        self.assertEqual({r["subject_id"] for r in results[0]}, {"Q1", "Q3"})


if __name__ == "__main__":
    unittest.main()
