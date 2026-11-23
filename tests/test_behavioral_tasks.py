from collections import Counter
import unittest

from analysis.behavioral_tasks import alternatives, panel
from analysis.format_pilot import INSTRUCTIONS
from exposurelab.design import Design, generate_units
from exposurelab.prompts import assertion, exposure_task


class BehavioralTaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("pilot", 192, 20261025)
        cls.units = generate_units(cls.design)

    def test_alternative_changes_only_assertion_object_and_metadata(self):
        unit = self.units[0]
        rows = list(alternatives([unit], self.design.seed))
        self.assertEqual(len(rows), 18)
        self.assertEqual({row["candidate"] for row in rows}, set(range(4)) - {unit.answer})
        for row in rows:
            target = exposure_task(unit, row["template"], row["wording"], self.design.seed).to_dict()
            self.assertEqual(row["options"], target["options"])
            self.assertEqual(row["option_values"], target["option_values"])
            expected = target["prompt"].replace(
                assertion(unit, row["template"]),
                assertion(unit, row["template"], row["candidate"]),
            )
            self.assertEqual(row["prompt"], expected)
            self.assertNotIn(unit.target, row["prompt"])
            self.assertEqual(row["split"], unit.split)

    def test_complete_panel_preserves_reversal_and_pilot_boundary(self):
        rows = panel(self.design, self.units, 0, "letter_only", [])
        self.assertEqual(len({r["task_id"] for r in rows}), len(rows))
        self.assertEqual(sum(r["task"] == "counterfactual_exposure" for r in rows), 3456)
        pairs = Counter()
        for row in rows:
            self.assertTrue(row["unit_id"].startswith("pilot:"))
            self.assertTrue(row["prompt"].endswith(INSTRUCTIONS["letter_only"]))
            if row["task"] == "pairwise":
                pairs[row["unit_id"], row["other_unit_id"], row["template"], row["comparison"]] += 1
        self.assertTrue(pairs)
        for (left, right, template, kind), count in pairs.items():
            self.assertEqual(count, pairs[right, left, template, kind])
