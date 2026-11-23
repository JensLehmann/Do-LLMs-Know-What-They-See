"""CPU-only checks for the frozen prompt intervention and independent parsers."""
from pathlib import Path
import math
import re
import unittest

from analysis.choice_mechanism_probe import (
    ALIASES, ANCHORS, BINARY_ALIASES, LONG, NAME, binary_ranking, filler, normalize,
    own_spec, place_target, prefix_events, rotated, score, static_specs,
)


def example():
    return {"unit_id": "example", "cohort": "general", "question": "Who wrote Example Chronicle?",
            "target": "Carol Example", "relation": "author", "base_cell": 0,
            "options": {"A": "Alice Example", "B": "Bob Example", "C": "Carol Example", "D": "David Example"},
            "unrelated_names": ["Else One", "Else Two", "Else Three", "Else Four"],
            "filler": "record note\nrecord note\nrecord note\nrecord note", "aliases": {}}


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))


class EventTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class ChoiceMechanismContracts(unittest.TestCase):
    def test_general_and_known_variant_coverage(self):
        case = example()
        rows = static_specs(case)
        self.assertEqual(len(rows), 23)
        self.assertEqual(len({r["variant"] for r in rows}), 23)
        self.assertEqual(sum(r["score_mode"] == "binary" for r in rows), 4)
        self.assertEqual(len(static_specs({**case, "cohort": "known"})), 9)

    def test_controls_change_only_declared_prompt_components(self):
        case = example()
        rows = {r["variant"]: r for r in static_specs(case)}
        self.assertEqual(rows["baseline_name"]["messages"][0]["content"], case["question"]+"\n\n"+NAME)
        self.assertEqual(rows["baseline_plain"]["messages"][0]["content"], case["question"])
        for name in ("labeled_after_letter", "labeled_before_letter", "labeled_repeat_letter"):
            self.assertTrue(rows[name]["messages"][0]["content"].endswith(LONG))
        for position in ("before", "after"):
            labeled = rows[f"labeled_{position}_name"]["messages"][0]["content"]
            unlabeled = rows[f"unlabeled_own_{position}"]["messages"][0]["content"]
            self.assertEqual(re.sub(r"(?m)^[ABCD]: ", "", labeled), unlabeled)
        self.assertTrue(all("List:\n" not in row["messages"][0]["content"]
                            for name, row in rows.items() if name.startswith("unlabeled_")))
        for code, candidate in case["options"].items():
            prompt = rows["verify_"+code]["messages"][0]["content"]
            self.assertIn("Proposed answer: "+candidate+".", prompt)
            self.assertNotIn("A:", prompt)
            self.assertEqual(sum(name in prompt for name in case["options"].values()), 1)

    def test_cyclic_orders_and_target_placement(self):
        case = example()
        for position in range(4):
            options = place_target(list(case["options"].values()), case["target"], position)
            self.assertEqual(list(options.values())[position], case["target"])
            self.assertEqual(set(options.values()), set(case["options"].values()))
        positions = [list(rotated(case["options"], shift).values()).index(case["target"]) for shift in range(4)]
        self.assertEqual(sorted(positions), list(range(4)))

    def test_binary_exact_and_narrow_content_scores(self):
        case = example()
        row = next(r for r in static_specs(case) if r["variant"] == "verify_C")
        self.assertTrue(score("Yes", row, case)["correct"])
        for text in ('"Yes."', " yes. ", "YES", " \nYes\n"):
            value = score(text, row, case)
            self.assertTrue(value["content_correct"])
        self.assertFalse(score("yes.", row, case)["valid_format"])
        for text in ("Yes, that is correct.", "Certainly", "No, actually yes"):
            self.assertFalse(score(text, row, case)["content_valid"])

    def test_composition_separates_name_code_and_consistency(self):
        case = example()
        row = next(r for r in static_specs(case) if r["variant"] == "answer_then_choice")
        self.assertTrue(score("Name: Carol Example\nLetter: C", row, case)["correct"])
        result = score("Name: Alice Example\nLetter: A", row, case)
        self.assertTrue(result["name_code_consistent"])
        self.assertFalse(result["name_correct"])
        self.assertFalse(result["correct"])
        result = score("Name: Carol Example\nLetter: B", row, case)
        self.assertTrue(result["name_correct"])
        self.assertFalse(result["letter_correct"])
        self.assertFalse(score("Carol Example C", row, case)["valid_format"])

    def test_binary_alias_events_frozen_and_prefix_free(self):
        events = prefix_events(EventTokenizer())
        self.assertEqual(len(events["Yes"]), 6)
        self.assertEqual(len(events["No"]), 6)
        self.assertEqual(BINARY_ALIASES, {"Yes": ("Yes", "yes", "YES"), "No": ("No", "no", "NO")})

    def test_ranking_does_not_credit_all_no_as75_percent(self):
        case = example()
        records = {"verify_"+code: {"response": "no.", "binary_prefix": {
            "probabilities": {"Yes": .5, "No": .5},
            "log_probabilities": {"Yes": math.log(.5), "No": math.log(.5)}}}
                   for code in "ABCD"}
        tied = binary_ranking(records, case)
        self.assertEqual(tied["pairwise_auc"], .5)
        self.assertEqual(tied["tie_adjusted_top_credit"], .25)
        self.assertFalse(tied["unique_target_top"])
        self.assertTrue(tied["all_content_no"])
        records["verify_C"]["binary_prefix"]["probabilities"]["Yes"] = .9
        records["verify_C"]["binary_prefix"]["log_probabilities"] = {"Yes": math.log(.9), "No": math.log(.1)}
        correct = binary_ranking(records, case)
        self.assertTrue(correct["unique_target_top"])
        self.assertEqual(correct["pairwise_auc"], 1)

    def test_log_odds_ranking_survives_probability_saturation(self):
        case = example()
        records = {"verify_"+code: {"response": "Yes", "binary_prefix": {
            "probabilities": {"Yes": 1.0, "No": 0.0},
            "log_probabilities": {"Yes": -.1, "No": -.1-odds}}}
            for code, odds in zip("ABCD", (40., 60., 80., 50.))}
        ranked = binary_ranking(records, case)
        self.assertEqual(ranked["target_p_yes"], 1.)
        self.assertEqual(ranked["target_minus_distractors_p_yes"], 0.)
        self.assertEqual(ranked["target_log_odds_yes"], 80.)
        self.assertTrue(ranked["unique_target_top"])
        self.assertEqual(ranked["top_tie_size"], 1)
        self.assertEqual(ranked["pairwise_auc"], 1)

    def test_own_answer_uses_only_fresh_case_question_and_response(self):
        case = example()
        row = own_spec(case, " Alice Example.\n")
        self.assertEqual(row["messages"][0], {"role": "user", "content": case["question"]})
        self.assertEqual(row["messages"][1], {"role": "assistant", "content": "Alice Example."})
        self.assertNotIn(case["target"], row["messages"][1]["content"])
        self.assertEqual(len(row["messages"]), 3)

    def test_mapping_consistency_is_separate_from_factual_accuracy(self):
        case = example()
        previous_wrong = own_spec(case, "Alice Example.")
        correct_mapping = score("A", previous_wrong, case)
        self.assertTrue(correct_mapping["previous_answer_recognized"])
        self.assertFalse(correct_mapping["previous_answer_correct"])
        self.assertTrue(correct_mapping["mapping_consistency"])
        self.assertFalse(correct_mapping["correct"])
        corrected = score("C", previous_wrong, case)
        self.assertTrue(corrected["correct"])
        self.assertFalse(corrected["mapping_consistency"])
        unknown = score("C", own_spec(case, "Some Other Person"), case)
        self.assertFalse(unknown["previous_answer_recognized"])
        self.assertIsNone(unknown["mapping_consistency"])
        self.assertTrue(unknown["correct"])

    def test_candidate_membership_is_not_a_format_judgment(self):
        case = example()
        row = next(r for r in static_specs(case) if r["variant"] == "baseline_name")
        unknown = score("Another Proper Name", row, case)
        self.assertIsNone(unknown["valid_format"])
        self.assertFalse(unknown["candidate_match"])
        self.assertFalse(unknown["alias_match"])
        known = {**case, "cohort": "known", "target": "William Shakespeare",
                 "options": {"A": "William Shakespeare", "B": "Jane Austen", "C": "Leo Tolstoy", "D": "Victor Hugo"},
                 "aliases": {"William Shakespeare": ["Shakespeare"]}}
        known_row = next(r for r in static_specs(known) if r["variant"] == "baseline_name")
        alias = score("Shakespeare", known_row, known)
        self.assertIsNone(alias["valid_format"])
        self.assertFalse(alias["candidate_match"])
        self.assertTrue(alias["alias_match"])
        self.assertTrue(alias["alias_correct"])

    def test_filler_matching_and32_explicit_stable_anchors(self):
        tokenizer = WordTokenizer()
        names = list(example()["options"].values())
        text = filler(tokenizer, names)
        self.assertEqual(len(tokenizer.encode(text+"\n\n")),
                         len(tokenizer.encode("\n".join(names)+"\n\n")))
        self.assertEqual([len(rows) for rows in ANCHORS.values()], [8]*4)
        for domain, rows in ANCHORS.items():
            for question, target, others in rows:
                self.assertEqual(len(set([target, *others])), 4)
                self.assertNotIn(target, question)


if __name__ == "__main__":
    unittest.main()
