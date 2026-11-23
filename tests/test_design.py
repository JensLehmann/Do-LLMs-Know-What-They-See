from collections import Counter
from dataclasses import asdict
import copy
import itertools
import unittest

from exposurelab.audit import audit_passages, TextAuditor
from exposurelab.design import Design, assigned_cell, generate_units, passages, unit_passages
from exposurelab.io import digest
from exposurelab.prompts import exposure_task, pairwise_task, question_tasks, unit_tasks
from exposurelab.relations import RELATIONS


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = Design("pilot", 192, 20261025)
        cls.units = generate_units(cls.design)

    def test_reproducibility_and_name_uniqueness(self):
        self.assertEqual(digest([asdict(u) for u in self.units]),
                         digest([asdict(u) for u in generate_units(self.design)]))
        names = [e for u in self.units for e in u.entities]
        self.assertEqual(len(names), len(set(names)))
        other = generate_units(Design("confirmatory", 192, 20261026))
        self.assertFalse(set(names).intersection(e for u in other for e in u.entities))

    def test_splits_and_all_six_counterfactual_conditions(self):
        self.assertEqual(Counter(u.split for u in self.units), {"train": 48, "validation": 48, "test": 96})
        for unit in self.units:
            self.assertEqual({assigned_cell(self.design, unit, run) for run in range(6)},
                             set(self.design.cells))
        for run in range(6):
            counts = Counter((u.relation, u.split, assigned_cell(self.design, u, run)) for u in self.units)
            for relation, split, cell in itertools.product(
                [r.key for r in RELATIONS], ["train", "validation", "test"], self.design.cells
            ):
                self.assertEqual(counts[relation, split, cell], 2 if split == "test" else 1)

    def test_rendered_counts_independent_of_generator_metadata(self):
        # Cover every relation and every cell with independent literal text counting.
        for relation in RELATIONS:
            unit = next(u for u in self.units if u.relation == relation.key)
            for run in range(6):
                m, f = assigned_cell(self.design, unit, run)
                rows = list(passages(self.design, [unit], run))
                for name in unit.entities:
                    self.assertEqual(sum(row["text"].count(name) for row in rows), m)
                for obj in unit.objects:
                    self.assertEqual(sum(unit.subject in row["text"] and obj in row["text"]
                                         for row in rows), 16)
                assertions = {template.format(s=unit.subject, o=unit.target) for template in relation.training}
                self.assertEqual(sum(row["text"] in assertions for row in rows), f)
                self.assertEqual(len(rows), 5 * m - 64)
                report = audit_passages(self.design, [unit], run, rows)
                self.assertEqual(report["status"], "passed")

    def test_missing_duplicate_and_unmarked_entity_are_rejected(self):
        unit = self.units[0]
        rows = list(passages(self.design, [unit], 0))
        with self.assertRaises(ValueError):
            audit_passages(self.design, [unit], 0, rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit_passages(self.design, [unit], 0, rows + rows[:1])
        changed = copy.deepcopy(rows)
        changed[0]["text"] += " " + unit.subject
        with self.assertRaises(ValueError):
            audit_passages(self.design, [unit], 0, changed)

    def test_low_and_high_dose_have_equal_paraphrase_diversity(self):
        unit = self.units[0]
        for run in range(6):
            _, f = assigned_cell(self.design, unit, run)
            rows = [row for row in passages(self.design, [unit], run) if row["fact"]]
            if f:
                self.assertEqual(Counter(row["template"] for row in rows),
                                 {f"fact:{i}": f // 4 for i in range(4)})
                self.assertEqual(min(row["band"] for row in rows), 0)
                self.assertEqual(max(row["band"] for row in rows), 15)
            else:
                self.assertEqual(rows, [])

    def test_infeasible_doses_fail_before_generation(self):
        for design in (Design("bad", 192, 1, entity_doses=(32, 256)),
                       Design("bad", 192, 1, fact_doses=(0, 4, 32)),
                       Design("bad", 193, 1)):
            with self.assertRaises(ValueError):
                design.validate()


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = generate_units(Design("pilot", 192, 20261025))

    def test_question_only_tasks_hide_every_candidate_answer(self):
        for unit in self.units[:12]:
            for task in question_tasks(unit, 7):
                if task.task in {"prospective", "answer_free", "abstention"}:
                    self.assertTrue(all(obj not in task.prompt for obj in unit.objects))
                    if task.task == "prospective":
                        self.assertIsNone(task.reference)
                else:
                    self.assertEqual(task.options[task.correct], unit.target)

    def test_exposure_prompts_contain_assertion_not_assignment(self):
        for unit in self.units[:12]:
            task = exposure_task(unit, 0, 1, 7)
            self.assertIn(unit.subject, task.prompt)
            self.assertIn(unit.target, task.prompt)
            self.assertEqual(set(task.option_values.values()), {0, .25, .5, .75, 1})
            self.assertIsNone(task.correct)
            for secret in ("base_cell", "entity_doses", "fact_doses", "M64", "M256", "F16"):
                self.assertNotIn(secret, task.prompt)

    def test_pairwise_split_separation_and_reversal(self):
        left = self.units[0]
        right = next(u for u in self.units if u.split == left.split and u.unit_id != left.unit_id)
        ab = pairwise_task(left, right)
        ba = pairwise_task(right, left)
        self.assertEqual(ab["options"]["A"], ba["options"]["B"])
        wrong = next(u for u in self.units if u.split != left.split)
        with self.assertRaises(ValueError):
            pairwise_task(left, wrong)


if __name__ == "__main__":
    unittest.main()
