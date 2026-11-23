from dataclasses import replace
import unittest

from analysis.compact_replay import compact_passages, repaired_design, select_replay, weighted_interleave
from exposurelab.audit import audit_passages
from exposurelab.design import Design, assigned_cell, generate_units, passages


class CompactReplayTest(unittest.TestCase):
    def test_counts_and_assertions_preserved_in_every_cell(self):
        base = Design("pilot", 192, 20261025)
        units = generate_units(base)
        for multiplier in (4, 8):
            design = repaired_design(base, units, multiplier)
            selected = {}
            for unit in units:
                selected.setdefault(assigned_cell(design, unit, 0), unit)
            sample = list(selected.values())
            compact = list(compact_passages(design, sample, 0))
            report = audit_passages(design, sample, 0, compact)
            self.assertEqual(report["status"], "passed")
            for before, after in zip(passages(design, sample, 0), compact, strict=True):
                self.assertEqual({k: v for k, v in before.items() if k != "text"},
                                 {k: v for k, v in after.items() if k != "text"})
                if before["fact"]:
                    self.assertEqual(before["text"], after["text"])
                else:
                    self.assertLess(len(after["text"]), len(before["text"]))
        with self.assertRaises(ValueError):
            repaired_design(replace(base, name="main"), units, 4)

    def test_replay_keeps_complete_documents_and_balances_token_prefixes(self):
        rows = ([{"kind": "instruction", "token_count": 30, "text": f"i{i}"} for i in range(100)]
                + [{"kind": "prose", "token_count": 10, "text": f"p{i}"} for i in range(200)]
                + [{"kind": "instruction", "token_count": 2049, "text": "too long"}])
        selected, stats = select_replay(rows)
        self.assertEqual(stats["retained_tokens"], {"instruction": 3000, "prose": 1000})
        self.assertEqual(stats["excluded_long_documents"], {"instruction": 1})
        self.assertEqual(len(selected), len({row["text"] for row in selected}))
        instruction, prose = 0, 0
        for row in selected:
            instruction += row["token_count"] if row["kind"] == "instruction" else 0
            prose += row["token_count"] if row["kind"] == "prose" else 0
            self.assertLessEqual(abs(instruction - 3 * prose), 30)
        self.assertEqual(selected, select_replay(rows)[0])
        with self.assertRaises(ValueError):
            select_replay([{"kind": "instruction", "token_count": 100}])
        with self.assertRaises(ValueError):
            list(weighted_interleave({"instruction": []}, {"instruction": 0}))


if __name__ == "__main__":
    unittest.main()
