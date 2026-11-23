import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from analysis.qwen_access_runtime import outcome_accounting, resolve_messages, select_tasks


class AccessRuntimeTests(unittest.TestCase):
    def test_sharding_keeps_dependencies_and_all_cases(self):
        rows = []
        for n in range(96):
            for variant in ("baseline_plain", "own_plain_then_choice", "verify_A"):
                rows.append(dict(unit_id=f"unit-{n:03d}", arm="thinking",
                                 task_id=f"{n}:{variant}", core=True))
        shards = [select_tasks(rows, "thinking", "full", n, 8) for n in range(8)]
        all_ids = [r["task_id"] for shard in shards for r in shard]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), {r["task_id"] for r in rows})
        for n in range(96):
            self.assertEqual(sum(any(r["unit_id"] == f"unit-{n:03d}" for r in shard)
                                 for shard in shards), 1)

    def task(self):
        return dict(dynamic=True, depends_on="plain", target="City A", cohort="general",
                    aliases={}, options={"A": "City A", "B": "City B"},
                    followup_user_message="Pick your previous answer's letter.")

    def test_second_turn_uses_only_final_answer(self):
        parent = {
            "scoring": {"status": "completed", "final_text": "City A"},
            "raw_response": "Misleading reasoning about City B </think> City A",
            "messages": [{"role": "user", "content": "Which city?"}],
        }
        legacy = SimpleNamespace(name_score=lambda *args: {"selected_entity": "City A", "correct": True})
        dynamic, messages, missing = resolve_messages(self.task(), {"plain": parent}, legacy)
        self.assertIsNone(missing)
        self.assertEqual(messages[1], {"role": "assistant", "content": "City A"})
        self.assertNotIn("reasoning", json.dumps(messages))
        self.assertTrue(dynamic["previous_answer_correct"])

    def test_censored_parent_does_not_become_an_empty_assistant_turn(self):
        parent = {"scoring": {"status": "truncated", "final_text": None}}
        _, messages, missing = resolve_messages(self.task(), {"plain": parent}, None)
        self.assertIsNone(messages)
        self.assertEqual(missing["status"], "dependency_unavailable")
        self.assertIsNone(missing["correct"])

    def test_dependency_must_already_exist(self):
        with self.assertRaises(ValueError):
            resolve_messages(self.task(), {}, None)

    def test_legacy_flow_retains_the_short_capped_reply_exactly(self):
        task = {**self.task(), "arm": "legacy"}
        parent = {"scoring": {"status": "truncated", "final_text": None},
                  "legacy_response": "The historical unfinished reply",
                  "messages": [{"role": "user", "content": "Which city?"}]}
        legacy = SimpleNamespace(name_score=lambda *a: {"selected_entity": None, "correct": False})
        _, messages, missing = resolve_messages(task, {"plain": parent}, legacy)
        self.assertIsNone(missing)
        self.assertEqual(messages[1]["content"], parent["legacy_response"])

    def test_empty_final_answer_is_unavailable_in_reasoning_flow(self):
        parent = {"scoring": {"status": "completed", "final_text": ""}}
        _, messages, missing = resolve_messages(self.task(), {"plain": parent}, None)
        self.assertIsNone(messages)
        self.assertEqual(missing["status"], "dependency_unavailable")

    def test_downstream_censoring_is_not_counted_as_completed_wrong(self):
        result = outcome_accounting([
            {"status": "completed", "correct": True},
            {"status": "truncated", "correct": None},
            {"status": "dependency_unavailable", "correct": None},
        ])
        self.assertEqual(result["completed_accuracy"], 1)
        self.assertEqual(result["censored"], 2)
        self.assertEqual(result["censoring_bounds"], [1 / 3, 1])

    def test_core_keeps_only_declared_tasks(self):
        rows = [dict(unit_id="u", arm="thinking", core=False, task_id="filler"),
                dict(unit_id="u", arm="thinking", core=True, task_id="plain")]
        self.assertEqual([r["task_id"] for r in select_tasks(rows, "thinking", "core", 0, 1)], ["plain"])


if __name__ == "__main__":
    unittest.main()
