import unittest

from natural.format_pilot import FAMILIES, qualifying_formats, response_field, summarize


class NaturalFormatTest(unittest.TestCase):
    def fixture(self):
        tasks = [
            {"task_id": f"{variant}:{family}:{i}", "format_variant": variant,
             "task": family, "options": {"A": "first", "B": "second"},
             "correct": "A" if family == "frequency_control" else "B"}
            for variant in ("one", "two") for family in FAMILIES for i in range(20)
        ]
        predictions = [{"task_id": row["task_id"], "response": "A"} for row in tasks]
        return tasks, predictions

    def test_only_format_and_counting_determine_pass(self):
        tasks, predictions = self.fixture()
        result = summarize(tasks, predictions, ("one", "two"))
        self.assertTrue(all(row["passes"] for row in result.values()))
        # Correctness of fictional factual answers does not choose a format.
        for row in tasks:
            if row["task"] != "frequency_control":
                row["correct"] = None
        self.assertEqual(result, summarize(tasks, predictions, ("one", "two")))
        for task, prediction in zip(tasks, predictions):
            if task["task"] == "frequency_control" and task["format_variant"] == "one":
                prediction["response"] = "B"
        result = summarize(tasks, predictions, ("one", "two"))
        self.assertFalse(result["one"]["passes"])
        self.assertTrue(result["two"]["passes"])

    def test_invalid_labels_are_not_silently_parsed(self):
        tasks, predictions = self.fixture()
        for row in predictions:
            row["response"] = "A: first"
        result = summarize(tasks, predictions, ("one", "two"))
        self.assertFalse(any(row["passes"] for row in result.values()))

    def test_partial_duplicate_and_mismatched_tasks_rejected(self):
        tasks, predictions = self.fixture()
        with self.assertRaises(ValueError):
            summarize(tasks, predictions[:-1], ("one", "two"))
        with self.assertRaises(ValueError):
            summarize(tasks + [tasks[0]], predictions + [predictions[0]], ("one", "two"))
        with self.assertRaises(ValueError):
            summarize(tasks, list(reversed(predictions)), ("one", "two"))

    def test_newline_is_an_explicit_field_delimiter_not_a_label_parser(self):
        self.assertEqual(response_field(" A\n\nQuestion:", "first_newline"), "A")
        self.assertEqual(response_field("A\n\nQuestion:", "eos_or_token_limit"), "A\n\nQuestion:")
        self.assertEqual(response_field("A: first\n", "first_newline"), "A: first")
        self.assertEqual(response_field("\nA", "first_newline"), "")
        self.assertEqual(response_field("The answer is A\n", "first_newline"), "The answer is A")
        with self.assertRaises(ValueError):
            response_field("A", "implicit")

    def test_comparison_groups_use_only_the_named_supported_models(self):
        stages = {
            "olmoe": {"completion": {"one": {"passes": True}, "two": {"passes": True}}},
            "pythia": {"completion": {"one": {"passes": False}, "two": {"passes": True}}},
        }
        policy = {"format_order": ["one", "two"], "comparison_groups": [
            {"name": "both", "mode": "completion", "stages": ["olmoe", "pythia"]},
        ]}
        self.assertEqual(qualifying_formats(stages, policy), {"both": "two"})
        with self.assertRaises(ValueError):
            qualifying_formats(stages, {**policy, "comparison_groups": [
                {"name": "unsupported", "mode": "chat", "stages": ["pythia"]}]})


if __name__ == "__main__":
    unittest.main()
