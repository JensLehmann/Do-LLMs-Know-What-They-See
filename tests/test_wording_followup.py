import tempfile
import unittest
from pathlib import Path

from analysis.wording_followup import build
from exposurelab.io import atomic_json, file_digest, read_jsonl, write_jsonl


class WordingFollowupTests(unittest.TestCase):
    def test_previous_answer_is_the_models_response_not_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            common = {
                "item_id": "u", "kind": "fact", "question": "Where was S born?",
                "options": {"A": "Correct City", "B": "Other City"},
                "reference": "Correct City", "correct_code": "A",
                "candidates": ["Correct City", "Other City"],
            }
            tasks = [
                {**common, "task_id": "u:free_name", "variant": "free_name",
                 "prompt": "Where was S born?\n\nGive only the name of the answer."},
                {**common, "task_id": "u:training_qa_question", "variant": "training_qa_question",
                 "prompt": "Name the birth city of S."},
            ]
            write_jsonl(p / "tasks.jsonl", tasks)
            write_jsonl(p / "shard/predictions.jsonl",
                        [{"task_id": "u:free_name", "response": "Wrong City"}])
            atomic_json(p / "shard/complete.json",
                        {"predictions_sha256": file_digest(p / "shard/predictions.jsonl")})
            atomic_json(p / "shard/metadata.json", {
                "model": {"model": "fixture", "revision": "a"*40},
                "tasks_sha256": file_digest(p / "tasks.jsonl")})
            build(p / "tasks.jsonl", [p / "shard/predictions.jsonl"], p / "new")
            rows = {r["variant"]: r for r in read_jsonl(p / "new/tasks.jsonl")}
            delayed = rows["free_before_options"]
            self.assertEqual(delayed["messages"][1]["content"], "Wrong City")
            self.assertFalse(delayed["reference_supplied"])
            self.assertNotIn("Correct City", delayed["messages"][0]["content"])
            self.assertEqual(rows["heldout_qa_plain"]["prompt"], "Where was S born?")
            self.assertFalse(rows["heldout_qa_plain"]["options_shown"])
            self.assertTrue(rows["training_qa_plus_name"]["prompt"].endswith(
                "Give only the name of the answer."))


if __name__ == "__main__":
    unittest.main()
