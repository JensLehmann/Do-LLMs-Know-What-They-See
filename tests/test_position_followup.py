from copy import deepcopy
import unittest

from analysis.acquisition_followup import CODE_INSTRUCTION
from analysis.position_followup import NAME_INSTRUCTION, balanced_order, variants


class PositionDiagnosticTest(unittest.TestCase):
    def fixture(self, uid="u"):
        question = "Who wrote Subject Chronicle?"
        options = {"A": "Correct Person", "B": "Other Person", "C": "Third Person", "D": "Fourth Person"}
        common = {"item_id": uid, "kind": "fact", "question": question, "options": options,
                  "reference": options["A"], "correct_code": "A", "candidates": list(options.values())}
        free = {**common, "task_id": uid+":free_name", "variant": "free_name",
                "prompt": question+"\n\n"+NAME_INSTRUCTION}
        plain = {**common, "task_id": uid+":heldout_qa_plain", "variant": "heldout_qa_plain",
                 "prompt": question}
        choice = {**common, "task_id": uid+":option_code", "variant": "option_code",
                  "prompt": question+"\n\n"+"\n".join(f"{k}: {v}" for k,v in options.items())
                  +"\n\n"+CODE_INSTRUCTION}
        return free, plain, choice

    def test_own_response_and_exact_order_changes(self):
        free, plain, choice = self.fixture()
        rows = {x["variant"]: x for x in variants(free, plain, choice, "Wrong Person")}
        self.assertEqual(rows["instruction_first_free"]["prompt"],
                         NAME_INSTRUCTION+"\n\n"+free["question"])
        self.assertTrue(rows["options_first_code"]["prompt"].endswith(free["question"]))
        self.assertEqual(rows["own_plain_before_options"]["messages"][1]["content"], "Wrong Person")
        self.assertFalse(rows["own_plain_before_options"]["reference_supplied"])
        self.assertEqual([k for k,v in rows.items() if v["reference_supplied"]],
                         ["supplied_fact_name_to_code"])
        self.assertNotIn(free["reference"], rows["instruction_first_free"]["prompt"])

    def test_changed_source_instructions_are_rejected(self):
        free, plain, choice = self.fixture()
        damaged = deepcopy(choice)
        damaged["prompt"] += " Changed."
        with self.assertRaises(ValueError):
            variants(free, plain, damaged, "answer")

    def test_all_variants_balance_across_gpu_shards(self):
        rows = [r for i in range(8) for r in variants(*self.fixture(str(i)), "own answer")]
        ordered = balanced_order(rows)
        self.assertEqual({r["task_id"] for r in rows}, {r["task_id"] for r in ordered})
        for shard in range(4):
            self.assertEqual(sorted(r["variant"] for r in ordered[shard::4]),
                             sorted([v for v in {r["variant"] for r in rows} for _ in range(2)]))


if __name__ == "__main__":
    unittest.main()
