from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from analysis.measurement_queue import TaskIndex, checkpoint_jobs, original_behavior_jobs, run_queue, verify_completion
from exposurelab.io import atomic_json, digest, file_digest, write_jsonl


def paths(root):
    return {
        "python": "/fixture/python", "protocol": str(root / "protocol.json"),
        "protocol_sha256": "protocol", "output": str(root / "results"),
        "measurement_source": "/fixture/measurement-source", "behavior_source": "/fixture/behavior-source",
        "design": "/fixture/design", "likelihood_tasks": "/fixture/likelihood.jsonl",
        "likelihood_tasks_sha256": "likelihood", "behavior_tasks": str(root / "tasks.jsonl"),
        "behavior_tasks_sha256": "tasks", "behavior_source_snapshot_sha256": "source",
    }


class MeasurementQueueTests(unittest.TestCase):
    def test_task_index_rejects_mutation_after_initial_hash_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            write_jsonl(path, [{"task_id": "a"}])
            expected = file_digest(path)
            index = TaskIndex()
            self.assertEqual(index.ids(path, expected), ["a"])
            write_jsonl(path, [{"task_id": "different"}])
            with self.assertRaises(ValueError):
                index.ids(path, expected)

    def test_full_seven_checkpoint_plan_and_original_remainder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            p = paths(root)
            jobs = []
            for name, count in zip(
                    ["run-00", "matched-control", "run-01", "run-02", "run-03", "run-04", "run-05"],
                    [127554, 257584, 127574, 127504, 127492, 127562, 127574], strict=True):
                retention = {kind: {"output": str(root / kind / name), "path": str(root / (kind + ".json")),
                                    "sha256": kind, "input_sha256": kind, "runner": kind + ".py"}
                             for kind in ("ifeval", "ifbench")}
                jobs += checkpoint_jobs(
                    name, {"path": str(root / name), "experiment_provenance_sha256": name},
                    0 if name == "matched-control" else int(name[-2:]), p,
                    {"calls": count, "logical_shards": 8, "tasks_sha256": "tasks"}, retention)
            self.assertEqual(len(jobs), 77)
            self.assertEqual(len({j["key"] for j in jobs}), 77)
            self.assertEqual(len({j["output"] for j in jobs}), 77)
            self.assertEqual(sum(j["count"] for j in jobs if j["kind"] == "retention"), 5887)
            self.assertEqual(sum(j["count"] for j in jobs if j["kind"] == "features"), 7 * 89088)
            self.assertEqual(sum(j["count"] for j in jobs if j["kind"] == "behavior"), 1022844)
            for job in jobs:
                if job["kind"] == "behavior":
                    self.assertIn("--protocol", job["command"])
                    self.assertEqual(job["command"][job["command"].index("--option-surface-policy") + 1],
                                     "bare_or_space")
            original = original_behavior_jobs(
                p, {"model": "fixture/hub", "revision": "1" * 40}, list(range(27)))
            self.assertEqual(len(original), 229)
            self.assertEqual(sum(j["count"] for j in original), 257584 - 27189)
            with self.assertRaises(ValueError):
                original_behavior_jobs(p, {"model": "fixture/hub", "revision": "1" * 40}, [1, 1])

    def test_shard_completion_rejects_wrong_order_even_when_hashes_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [{"task_id": "a"}, {"task_id": "b"}, {"task_id": "c"}]
            write_jsonl(root / "tasks.jsonl", tasks)
            job = original_behavior_jobs(paths(root), {"model": "fixture/hub", "revision": "1" * 40}, [])[0]
            job.update(output=str(root / "shard"), count=3, shard=0, shards=1,
                       tasks_sha256=file_digest(root / "tasks.jsonl"))
            folder = Path(job["output"]);folder.mkdir()
            metadata = {
                "model": job["model"], "protocol_sha256": job["protocol_sha256"],
                "tasks_sha256": job["tasks_sha256"], "shard": 0, "shards": 1,
                "source_snapshot_sha256": job["source_snapshot_sha256"],
                "prompt_mode": "chat", "option_surface_policy": "bare_or_space",
            }
            atomic_json(folder / "metadata.json", metadata)
            for ordered in (tasks, tasks[::-1]):
                write_jsonl(folder / "predictions.jsonl", ordered)
                atomic_json(folder / "complete.json", {
                    "status": "complete", "tasks": 3, "metadata_sha256": digest(metadata),
                    "predictions_sha256": file_digest(folder / "predictions.jsonl"),
                })
                if ordered == tasks:
                    self.assertEqual(verify_completion(job)["status"],
                                     "generation_hashes_identity_and_coverage_verified")
                else:
                    with self.assertRaises(ValueError):
                        verify_completion(job)

    def test_occupied_gpu_does_not_launch_and_failed_job_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = [
                {"key": str(i), "output": str(root / str(i)), "source": "/fixture/source",
                 "minimum_seconds": 1, "command": ["python", "fixture.py"]}
                for i in range(2)
            ]
            deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
            with patch("analysis.measurement_queue.subprocess.check_output", return_value="123\n"), \
                    patch("analysis.measurement_queue.subprocess.Popen") as launch:
                with self.assertRaises(RuntimeError):
                    run_queue(jobs, [0], root / "occupied", deadline, hf_home="/fixture/hf",
                              maximum_seconds=3600)
                launch.assert_not_called()
            failed, succeeded = Mock(pid=100), Mock(pid=101)
            failed.poll.return_value = 1
            succeeded.poll.return_value = 0
            with patch("analysis.measurement_queue.subprocess.check_output", return_value=""), \
                    patch("analysis.measurement_queue.subprocess.Popen", side_effect=[failed, succeeded]) as launch, \
                    patch("analysis.measurement_queue.verify_completion", return_value={"status": "verified"}), \
                    patch("analysis.measurement_queue.time.sleep"):
                result = run_queue(jobs, [0], root / "run", deadline, hf_home="/fixture/hf",
                                   maximum_seconds=3600)
                self.assertEqual(launch.call_count, 2)
                self.assertEqual(set(result["failed"]), {"0"})
                self.assertEqual(set(result["completed"]), {"1"})
                self.assertEqual(result["status"], "completed_queue_with_failures")

    def test_wall_limit_stops_only_the_owned_worker_and_preserves_incomplete_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = {"key": "one", "output": str(root / "model"), "source": "/fixture/source",
                   "minimum_seconds": 1, "command": ["python", "fixture.py"]}
            child, clock = Mock(pid=12345), [0.]
            child.poll.return_value = None
            child.wait.return_value = -15
            deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
            with patch("analysis.measurement_queue.subprocess.check_output", return_value=""), \
                    patch("analysis.measurement_queue.subprocess.Popen", return_value=child), \
                    patch("analysis.measurement_queue.time.monotonic", side_effect=lambda: clock[0]), \
                    patch("analysis.measurement_queue.time.sleep",
                          side_effect=lambda _: clock.__setitem__(0, 60.)), \
                    patch("analysis.measurement_queue.os.killpg") as stop:
                result = run_queue([job], [0], root / "queue", deadline,
                                   hf_home="/fixture/hf", maximum_seconds=60)
                self.assertEqual(result["status"], "allocation_limit_preserve_partial")
                self.assertEqual(result["interrupted"], ["one"])
                self.assertFalse(result["completed"])
                stop.assert_called_once()
                self.assertEqual(stop.call_args.args[0], 12345)


if __name__ == "__main__":
    unittest.main()
