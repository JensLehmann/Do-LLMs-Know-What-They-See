"""Contract checks for the independently implemented replay; no model required."""

from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import unittest

from analysis.independent_choice_replay import (
    LONG_INSTRUCTION, SHORT_INSTRUCTION, file_sha, make_case, normalize_name,
    own_answer_spec, prompt_specs, score_response, select_units, summarize, write_json,
)


def fixture_case():
    unit = {
        "unit_id": "fixture:author:0001", "relation": "author", "base_cell": 2,
        "split": "test", "subject": "Varaven Chronicle",
        "objects": ["Aster Nameline", "Bellora Nameline", "Ceder Nameline", "Doran Nameline"],
        "answer": 1,
    }
    question = "Who wrote Varaven Chronicle?"
    options = dict(zip("ABCD", unit["objects"]))
    target = unit["objects"][1]
    choice_prompt = question + "\n\n" + "\n".join(f"{k}: {v}" for k, v in options.items())
    choice_prompt += "\n\n" + LONG_INSTRUCTION
    tasks = {
        "answer_free": {"task_id": "free", "prompt": question + "\n\nGive only the name of the answer.",
                        "reference": target},
        "answer_free_plain": {"task_id": "plain", "prompt": question, "reference": target},
        "answer_choice": {"task_id": "choice", "prompt": choice_prompt,
                          "reference": target, "options": options, "correct": "B"},
    }
    cells = [(m, f) for m in (64, 256) for f in (0, 4, 16)]
    case = make_case(unit, tasks, general=True, sentinel=False,
                     rotations=[1, 2, 5, 0, 4, 3], cells=cells)
    return unit, tasks, case


class IndependentChoiceReplayTest(unittest.TestCase):
    def test_selection_is_balanced_and_does_not_read_outcomes(self):
        units = [
            {"unit_id": f"{relation}:{base}:{i}", "relation": relation,
             "base_cell": base, "split": "test", "correct": bool(i)}
            for relation in ("author", "founder") for base in range(6) for i in range(4)
        ]
        selected = select_units(units)
        changed = [{**u, "correct": not u["correct"], "response": "different"} for u in units]
        self.assertEqual(selected, select_units(changed))
        self.assertEqual(selected, select_units(list(reversed(units))))
        by_id = {u["unit_id"]: u for u in units}
        counts = Counter((by_id[u]["relation"], by_id[u]["base_cell"]) for u in selected)
        self.assertEqual(set(counts.values()), {1})
        self.assertEqual(len(counts), 12)
        with self.assertRaises(ValueError):
            select_units(units, per_stratum=0)

    def test_short_wording_is_the_only_changed_part_and_rotation_covers_codes(self):
        _, _, case = fixture_case()
        specs = {s["variant"]: s for s in prompt_specs(case)}
        old = specs["choice_original"]["messages"][0]["content"]
        new = specs["choice_short"]["messages"][0]["content"]
        self.assertEqual(new, old.removesuffix(LONG_INSTRUCTION) + SHORT_INSTRUCTION)
        self.assertEqual(specs["choice_original"]["max_new_tokens"], 8)
        self.assertEqual(specs["choice_long_cap48"]["max_new_tokens"], 48)
        self.assertEqual(specs["choice_long_cap48"]["messages"], specs["choice_original"]["messages"])
        rotations = [specs["choice_original"]] + [specs[f"choice_rotate_{i}"] for i in (1, 2, 3)]
        self.assertEqual({s["correct_code"] for s in rotations}, set("ABCD"))
        for spec in rotations:
            self.assertEqual(spec["options"][spec["correct_code"]], case["target"])
            self.assertEqual(set(spec["options"].values()), set(case["options"].values()))
        self.assertIn("without its letter", specs["choice_option_text"]["messages"][0]["content"])
        self.assertEqual(specs["choice_option_text"]["score_mode"], "name")

    def test_bad_key_or_reference_leak_is_rejected(self):
        unit, tasks, _ = fixture_case()
        bad = copy.deepcopy(tasks)
        bad["answer_choice"]["correct"] = "A"
        with self.assertRaises(ValueError):
            make_case(unit, bad, general=True, sentinel=False,
                      rotations=[0, 1, 2, 3, 4, 5], cells=[(64, 0)] * 6)
        bad = copy.deepcopy(tasks)
        bad["answer_free"]["prompt"] += " Bellora Nameline"
        with self.assertRaises(ValueError):
            make_case(unit, bad, general=True, sentinel=False,
                      rotations=[0, 1, 2, 3, 4, 5], cells=[(64, 0)] * 6)

    def test_name_normalization_and_letter_scoring_have_different_contracts(self):
        _, _, case = fixture_case()
        specs = {s["variant"]: s for s in prompt_specs(case)}
        self.assertEqual(normalize_name(' "BELLORA   Nameline." '), "bellora nameline")
        self.assertTrue(score_response("Bellora Nameline.", specs["free_original"], case)["correct"])
        self.assertFalse(score_response("The answer is Bellora Nameline.", specs["free_original"], case)["correct"])
        self.assertTrue(score_response("B", specs["choice_original"], case)["correct"])
        self.assertFalse(score_response("b", specs["choice_original"], case)["valid_format"])
        self.assertFalse(score_response("B.", specs["choice_original"], case)["valid_format"])
        self.assertFalse(score_response("Bellora Nameline", specs["choice_original"], case)["valid_format"])

    def test_two_turn_context_uses_the_actual_generated_answer_not_the_gold(self):
        _, _, case = fixture_case()
        wrong_answer = "Aster Nameline."
        spec = own_answer_spec(case, wrong_answer)
        self.assertEqual(spec["messages"][1], {"role": "assistant", "content": wrong_answer})
        self.assertEqual(spec["messages"][0]["content"], case["plain_prompt"])
        self.assertEqual(spec["correct_code"], "B")
        supplied = next(s for s in prompt_specs(case) if s["variant"] == "supplied_name")
        self.assertTrue(supplied["messages"][0]["content"].startswith("The answer is Bellora Nameline."))

    def test_summary_requires_complete_panel_and_retains_invalid_rotation_cases(self):
        _, _, case = fixture_case()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            panel = root / "panel.json"
            write_json(panel, {"models": {"run-00": {"kind": "continued", "case_ids": [case["unit_id"]]}}})
            specs = {s["variant"]: s for s in prompt_specs(case)}
            records = {}
            for name in ("choice_original", "choice_short", "choice_rotate_1",
                         "choice_rotate_2", "choice_rotate_3"):
                response = "not a label"
                records[name] = {
                    "response": response, "score_mode": "code", "hit_token_cap": False,
                    "score": score_response(response, specs[name], case),
                }
            folder = root / "run-00/shard-00"
            folder.mkdir(parents=True)
            row = {"unit_id": case["unit_id"], "cohorts": ["general"],
                   "assignment": {"fact_dose": 16}, "records": records}
            (folder / "cases.jsonl").write_text(json.dumps(row) + "\n")
            write_json(folder / "metadata.json", {
                "model_label": "run-00", "case_ids": [case["unit_id"]],
                "panel_sha256": file_sha(panel),
            })
            write_json(folder / "complete.json", {
                "status": "complete", "cases_sha256": file_sha(folder / "cases.jsonl"),
                "metadata_sha256": file_sha(folder / "metadata.json"),
            })
            result = summarize(panel, [root / "run-00"], root / "result.json")
            consistency = result["models"]["run-00"]["general"]["permutation_consistency"]
            self.assertEqual(consistency["all_four_valid"], 0)
            self.assertEqual(consistency["same_code_all_four"], 0)
            self.assertEqual(consistency["same_entity_all_four"], 0)
            write_json(panel, {"models": {"run-00": {"kind": "continued",
                                                   "case_ids": [case["unit_id"], "missing"]}}})
            with self.assertRaises(ValueError):
                summarize(panel, [root / "run-00"], root / "bad-result.json")


if __name__ == "__main__":
    unittest.main()
