import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.natural_data import load_behavior, load_features
from exposurelab.io import file_digest

TASK_SHA = "a" * 64


def write(path, value):
    path.write_text(json.dumps(value))


def behavior_fixture(root):
    tasks = [{"task_id": f"t{i}", "unit_id": "natural:u0", "task": "exposure",
              "options": {"A": "yes", "B": "no"}, "option_values": {"A": 1, "B": 0}}
             for i in range(3)]
    for shard in (0, 1):
        p = root / f"behavior-base-{shard:02d}"
        p.mkdir()
        rows = [{"task_id": t["task_id"], "unit_id": t["unit_id"], "task": t["task"],
                 "response": "A", "raw_decoded_response": "A\n",
                 "generated_tokens": 2, "generated_token_ids": [1, 2],
                 "option_log_probabilities": {"A": math.log(.7), "B": math.log(.3)},
                 "option_probabilities": {"A": .7, "B": .3}, "option_mass": 1.,
                 "expected_score": .7, "valid_label": True, "reached_token_limit": False}
                for t in tasks[shard::2]]
        (p / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        write(p / "metadata.json", {
            "stage": "base", "shard": shard, "shards": 2, "tasks_sha256": TASK_SHA,
            "policy_sha256": "p", "computation_dtype": "bfloat16",
            "option_surface_policy": "bare_or_space", "response_termination": "first_newline"})
        write(p / "complete.json", {
            "status": "natural_response_recording_complete_correctness_unscored",
            "policy_sha256": "p", "tasks": len(rows),
            "responses_sha256": file_digest(p / "responses.jsonl"),
            "metadata_sha256": file_digest(p / "metadata.json")})
    return tasks


class NaturalDataTest(unittest.TestCase):
    def test_complete_shard_coverage_and_recomputed_option_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = behavior_fixture(root)
            rows, report = load_behavior(root, "base", tasks, tasks_sha256=TASK_SHA,
                                         collected=True, shards=2)
            self.assertEqual(len(rows), 3)
            self.assertEqual(report["exposure"]["valid_option_labels"], 3)
            p = root / "behavior-base-00"
            records = [json.loads(x) for x in (p / "responses.jsonl").read_text().splitlines()]
            records[0]["option_mass"] = .9
            (p / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
            complete = json.loads((p / "complete.json").read_text())
            complete["responses_sha256"] = file_digest(p / "responses.jsonl")
            write(p / "complete.json", complete)
            with self.assertRaises(ValueError):
                load_behavior(root, "base", tasks, tasks_sha256=TASK_SHA, collected=True, shards=2)

    def test_missing_shard_and_wrong_task_binding_cannot_be_analyzed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = behavior_fixture(root)
            with self.assertRaises(ValueError):
                load_behavior(root, "base", tasks, tasks_sha256="wrong", collected=True, shards=2)
            (root / "behavior-base-01/complete.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_behavior(root, "base", tasks, tasks_sha256=TASK_SHA, collected=True, shards=2)

    def test_activation_alignment_uses_full_task_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "feature-base"
            p.mkdir()
            tasks = [
                {"task_id": "u0:assertion:w0", "unit_id": "u0", "family": "assertion", "wording": 0, "capture": True},
                {"task_id": "u0:assertion:w1", "unit_id": "u0", "family": "assertion", "wording": 1, "capture": True},
                {"task_id": "u0:answer_likelihood", "unit_id": "u0", "family": "answer", "wording": 0, "capture": False},
                {"task_id": "u0:cue", "unit_id": "u0", "family": "cue", "wording": 0, "capture": True},
            ]
            scores = [{**t, "input_token_ids": [1, 2, 3], "input_tokens": 3,
                       "target_start": 3 if t["family"] == "cue" else 1,
                       "scored_tokens": 0 if t["family"] == "cue" else 2,
                       "log_probability": None if t["family"] == "cue" else -2.,
                       "mean_log_probability": None if t["family"] == "cue" else -1.} for t in tasks]
            (p / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in scores))
            rows = [t for t in tasks if t["capture"]]
            (p / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            np.save(p / "features.npy", np.zeros((3, 4, 2, 2), dtype=np.float16))
            write(p / "metadata.json", {"stage": "base", "tasks_sha256": TASK_SHA,
                                       "computation_dtype": "float32", "feature_dtype": "float16",
                                       "allow_tf32": False, "layers": [1, 2, 3, 4]})
            complete = {"status": "natural_feature_export_complete", "tasks": 4,
                        "files_sha256": {name: file_digest(p / name) for name in
                                         ("scores.jsonl", "rows.jsonl", "features.npy", "metadata.json")}}
            write(p / "complete.json", complete)
            result = load_features(root, "base", [{"unit_id": "u0"}], tasks,
                                   tasks_sha256=TASK_SHA, collected=True)
            self.assertEqual(result["matrices"]["assertion", 0].shape, (1, 4, 2, 2))
            rows.reverse()
            (p / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            complete["files_sha256"]["rows.jsonl"] = file_digest(p / "rows.jsonl")
            write(p / "complete.json", complete)
            with self.assertRaises(ValueError):
                load_features(root, "base", [{"unit_id": "u0"}], tasks,
                              tasks_sha256=TASK_SHA, collected=True)


if __name__ == "__main__":
    unittest.main()
