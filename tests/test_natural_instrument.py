import unittest

from natural.instrument import choose_distractors, natural_tasks, OPTION_PREFIX
from natural.measurement import validate_tasks
from natural.feature_export import encode_feature_task


def unit():
    return {
        "unit_id": "natural:P159:Q1:Q2", "relation": "headquarters", "split": "test",
        "subject_name": "Example Works", "target_id": "Q2", "target_name": "Oldtown",
        "accepted_entity_ids": ["Q2", "Q3"], "accepted_names": ["Oldtown", "Newtown"],
        "question": 'Name one place where "Example Works" had been headquartered by the reference time.',
        "reference_time": "2026-10-27T05:00:00+00:00",
        "temporal_scope": "event_by_reference_time",
    }


def pool():
    return [{"item_id": f"Q{i}", "name": name} for i, name in enumerate(
        ["Oldtown", "Newtown", "Elsewhere", "Overthere", "Faraway", "Elsewhere"], 2)]


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(x) for x in text]


class NaturalInstrumentTest(unittest.TestCase):
    def test_coverage_historical_scope_and_no_candidate_answer_in_prospective_tasks(self):
        u = unit()
        tasks, features = natural_tasks(u, choose_distractors(u, pool(), 123), 123)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len(features), 4)
        validate_tasks(tasks, "natural")
        for task in tasks:
            self.assertEqual(task["reference_time"], u["reference_time"])
            self.assertIn("a relationship need not still hold", task["prompt"])
            self.assertFalse(task["prompt"].endswith("Answer:"))
            if task["task"] in {"prospective", "abstention", "answer_free"}:
                self.assertNotIn("Oldtown", task["prompt"])
                self.assertNotIn("Newtown", task["prompt"])
                self.assertIn(u["question"], task["prompt"])
        self.assertEqual(sum(t["task"] == "exposure" for t in tasks), 6)
        self.assertEqual(sum(t["task"] == "truth" for t in tasks), 2)
        self.assertEqual(sum(t["capture"] for t in features), 3)

    def test_distractors_exclude_all_historical_answers_and_duplicate_names(self):
        d = choose_distractors(unit(), pool(), 123)
        self.assertEqual(len(d), 3)
        self.assertEqual({r["name"] for r in d}, {"Elsewhere", "Overthere", "Faraway"})
        with self.assertRaises(ValueError):
            natural_tasks(unit(), [{"item_id": "Q3", "name": "Newtown"}, *d[:2]], 123)

    def test_seeded_options_reproduce_and_keep_rating_meanings(self):
        u = unit()
        d = choose_distractors(u, pool(), 12)
        a, _ = natural_tasks(u, d, 12)
        b, _ = natural_tasks(u, d, 12)
        self.assertEqual(a, b)
        for task in a:
            if task["task"] == "exposure":
                self.assertEqual(set(task["option_values"].values()), {0, .25, .5, .75, 1})
                best = next(k for k, v in task["options"].items() if v == "extremely familiar")
                self.assertEqual(task["option_values"][best], 1)
        self.assertEqual(OPTION_PREFIX.count("Answer: A"), 1)
        self.assertEqual(OPTION_PREFIX.count("Answer: B"), 1)

    def test_likelihood_prefix_and_cue_have_distinct_scoring_boundaries(self):
        tasks, features = natural_tasks(unit(), choose_distractors(unit(), pool(), 1), 1)
        tokenizer = ToyTokenizer()
        for task in features:
            ids, start = encode_feature_task(task, tokenizer)
            if task["family"] == "answer":
                prefix = "".join(map(chr, ids[:start]))
                self.assertTrue(prefix.endswith("\nAnswer:"))
                self.assertEqual("".join(map(chr, ids[start:])), " Oldtown")
            elif task["family"] == "cue":
                self.assertEqual(start, len(ids))
                self.assertNotIn("headquartered", task["text"])
            else:
                self.assertEqual(start, 1)
                self.assertIn("Oldtown", task["text"])

    def test_source_relation_direction_and_generic_place_scope(self):
        u = unit()
        _, features = natural_tasks(u, choose_distractors(u, pool(), 1), 1)
        for f in features:
            if f["family"] == "assertion":
                self.assertNotIn("city", f["text"])
                self.assertNotIn(" is headquartered", f["text"])


if __name__ == "__main__":
    unittest.main()
