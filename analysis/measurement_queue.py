"""Bounded scheduling and completion checks for fixed checkpoint measurements."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl


class TaskIndex:
    """Hash and index each fixed input once while rejecting subsequent changes."""

    def __init__(self):
        self.files = {}

    def ids(self, path, expected):
        path = Path(path)
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        key = (str(path.resolve()), expected)
        if key not in self.files:
            checksum, ids = hashlib.sha256(), []
            with path.open("rb") as stream:
                for raw in stream:
                    checksum.update(raw)
                    ids.append(json.loads(raw)["task_id"])
            after = path.stat()
            if (checksum.hexdigest() != expected or len(ids) != len(set(ids))
                    or stamp != (after.st_size, after.st_mtime_ns, after.st_ino)):
                raise ValueError("Canonical task bytes or unique identities differ.")
            self.files[key] = (stamp, ids)
        prior, ids = self.files[key]
        if prior != stamp:
            raise ValueError("A verified task file changed during the measurement queue.")
        return ids


def original_behavior_jobs(paths, identity, completed_shards):
    """Preserve the original model's existing 256-way deterministic partition."""
    if (set(identity) != {"model", "revision"}
            or len(completed_shards) != len(set(completed_shards))
            or any(type(shard) is not int or not 0 <= shard < 256 for shard in completed_shards)):
        raise ValueError("Invalid original identity or completed-shard set.")
    jobs = []
    for shard in range(256):
        if shard in completed_shards:
            continue
        folder = Path(paths["output"]) / "original" / "behavior" / f"shard-{shard:03d}"
        jobs.append({
            "key": f"original-behavior-{shard:03d}", "kind": "behavior",
            "checkpoint": "original", "model": identity, "shard": shard, "shards": 256,
            "count": len(range(shard, 257584, 256)), "minimum_seconds": 300,
            "source": paths["behavior_source"], "output": str(folder),
            "tasks": paths["behavior_tasks"], "tasks_sha256": paths["behavior_tasks_sha256"],
            "protocol_sha256": paths["protocol_sha256"],
            "source_snapshot_sha256": paths["behavior_source_snapshot_sha256"],
            "command": [
                paths["python"], "-m", "exposurelab.evaluate",
                "--model", identity["model"], "--revision", identity["revision"],
                "--tasks", paths["behavior_tasks"], "--output", str(folder),
                "--protocol", paths["protocol"], "--device", "cuda:0",
                "--prompt-mode", "chat", "--option-surface-policy", "bare_or_space",
                "--shards", "256", "--shard", str(shard),
            ],
        })
    return jobs


def checkpoint_jobs(name, identity, assignment, paths, behavior, retention_policies):
    """Build the fixed eight behavioral, one feature and two retention jobs."""
    if (name not in {*(f"run-{i:02d}" for i in range(6)), "matched-control"}
            or assignment != (0 if name == "matched-control" else int(name[-2:]))
            or set(identity) != {"path", "experiment_provenance_sha256"}
            or behavior["logical_shards"] != 8):
        raise ValueError("Invalid main checkpoint identity, assignment or shard count.")
    python, protocol = paths["python"], paths["protocol"]
    output = Path(paths["output"]) / name
    common = {
        "checkpoint": name, "model": identity, "protocol_sha256": paths["protocol_sha256"],
        "source": paths["measurement_source"],
    }
    jobs = []
    for benchmark, count in (("ifeval", 541), ("ifbench", 300)):
        spec = retention_policies[benchmark]
        jobs.append({
            **common, "key": f"{name}-{benchmark}", "kind": "retention",
            "benchmark": benchmark, "count": count, "output": spec["output"],
            "policy": spec["path"], "policy_sha256": spec["sha256"],
            "input_sha256": spec["input_sha256"], "minimum_seconds": 2400,
            "command": [python, "-u", spec["runner"], spec["path"], name],
        })
    jobs.append({
        **common, "key": f"{name}-features", "kind": "features", "count": 89088,
        "assignment": assignment, "tasks_sha256": paths["likelihood_tasks_sha256"],
        "output": str(output / "features"), "minimum_seconds": 1800,
        "command": [python, "-m", "analysis.measurement_export",
                    "--model", identity["path"], "--design", paths["design"],
                    "--tasks", paths["likelihood_tasks"], "--output", str(output / "features"),
                    "--run", str(assignment), "--protocol", protocol,
                    "--device", "cuda:0", "--batch-size", "8"],
    })
    for shard in range(8):
        folder = output / "behavior" / f"shard-{shard:03d}"
        jobs.append({
            **common, "key": f"{name}-behavior-{shard:03d}", "kind": "behavior",
            "source": paths["behavior_source"], "output": str(folder),
            "shard": shard, "shards": 8, "count": len(range(shard, behavior["calls"], 8)),
            "tasks": paths["behavior_tasks"], "tasks_sha256": behavior["tasks_sha256"],
            "source_snapshot_sha256": paths["behavior_source_snapshot_sha256"],
            "minimum_seconds": 1800,
            "command": [python, "-m", "exposurelab.evaluate",
                        "--model", identity["path"], "--tasks", paths["behavior_tasks"],
                        "--output", str(folder), "--protocol", protocol,
                        "--device", "cuda:0", "--prompt-mode", "chat",
                        "--option-surface-policy", "bare_or_space",
                        "--shards", "8", "--shard", str(shard)],
        })
    return jobs


def verify_completion(job, task_index=None):
    """Validate coverage and saved identities; token/array audits remain separate."""
    folder = Path(job["output"])
    complete = read_json(folder / "complete.json")
    metadata = read_json(folder / "metadata.json")
    if metadata["model"] != job["model"]:
        raise ValueError("Measurement model identity differs from the admitted checkpoint.")
    if job["kind"] == "retention":
        if (complete["status"] != "generation_complete_unscored"
                or complete["examples"] != job["count"]
                or metadata["policy_sha256"] != job["policy_sha256"]
                or file_digest(Path(job["policy"])) != job["policy_sha256"]
                or metadata["input_sha256"] != job["input_sha256"]
                or metadata["batch_size"] != 8
                or metadata["examples"] != job["count"]
                or metadata["prompt_mode"] != "native_user_chat_no_system"
                or metadata["computation_dtype"] != "float32"
                or metadata["weight_loading_dtype"] != "bfloat16"
                or metadata["allow_tf32"] is not False
                or metadata["generation"]["max_new_tokens"] != 2048
                or metadata["generation"]["do_sample"] is not False
                or metadata["generation"]["num_beams"] != 1
                or complete["metadata_sha256"] != file_digest(folder / "metadata.json")
                or complete["responses_sha256"] != file_digest(folder / "responses.jsonl")):
            raise ValueError("Retention generation coverage, arithmetic or hashes differ.")
        policy = read_json(Path(job["policy"]))
        examples = list(read_jsonl(Path(policy["input"]["path"])))
        rows = list(read_jsonl(folder / "responses.jsonl"))
        if (len(rows) != job["count"] or len(examples) != job["count"]
                or file_digest(Path(policy["input"]["path"])) != job["input_sha256"]
                or [(r["key"], r["prompt"]) for r in rows] !=
                [(r["key"], r["prompt"]) for r in examples]):
            raise ValueError("Retention outputs do not cover the exact ordered benchmark.")
    else:
        if (complete["status"] != "complete" or complete["tasks"] != job["count"]
                or metadata["protocol_sha256"] != job["protocol_sha256"]
                or metadata["tasks_sha256"] != job["tasks_sha256"]
                or complete["metadata_sha256"] != digest(metadata)):
            raise ValueError("Measurement completion coverage or protocol differs.")
        if job["kind"] == "behavior":
            if (metadata["shard"] != job["shard"] or metadata["shards"] != job["shards"]
                    or metadata["source_snapshot_sha256"] != job["source_snapshot_sha256"]
                    or metadata["prompt_mode"] != "chat"
                    or metadata["option_surface_policy"] != "bare_or_space"
                    or complete["predictions_sha256"] != file_digest(folder / "predictions.jsonl")):
                raise ValueError("Behavioral source, surface policy, sharding or bytes differ.")
            index = task_index if task_index is not None else TaskIndex()
            ids = index.ids(job["tasks"], job["tasks_sha256"])[job["shard"]::job["shards"]]
            rows = list(read_jsonl(folder / "predictions.jsonl"))
            if (len(rows) != job["count"]
                    or [r["task_id"] for r in rows] != ids):
                raise ValueError("Behavioral outputs lack exact ordered shard coverage.")
        elif job["kind"] == "features":
            if (metadata["run"] != job["assignment"] or metadata["batch_size"] != 8
                    or complete["scores_sha256"] != file_digest(folder / "scores.jsonl")
                    or set(complete["activation_exports_sha256"]) != {"assertions", "cue-only"}):
                raise ValueError("Feature assignment, count or files differ.")
            if sum(1 for _ in read_jsonl(folder / "scores.jsonl")) != job["count"]:
                raise ValueError("Feature likelihood coverage is incomplete.")
            for kind, expected in complete["activation_exports_sha256"].items():
                child = folder / kind
                record = read_json(child / "metadata.json")
                if (file_digest(child / "metadata.json") != expected
                        or record["features_sha256"] != file_digest(child / "features.npz")
                        or record["rows_sha256"] != file_digest(child / "rows.jsonl")):
                    raise ValueError("Activation export bytes differ.")
        else:
            raise ValueError("Unknown measurement kind.")
    return {
        "status": "generation_hashes_identity_and_coverage_verified",
        "key": job["key"], "complete_sha256": file_digest(folder / "complete.json"),
        "remaining": "Independent token/array validation, scoring and statistical analysis.",
    }


def run_queue(jobs, gpus, output, deadline, *, hf_home, maximum_seconds):
    """Run independent one-GPU workers without retrying failed scientific jobs."""
    if (not jobs or not gpus or len(set(gpus)) != len(gpus)
            or any(type(gpu) is not int or gpu < 0 for gpu in gpus)
            or len({job["key"] for job in jobs}) != len(jobs)
            or len({job["output"] for job in jobs}) != len(jobs)
            or not 0 < maximum_seconds <= 24 * 3600):
        raise ValueError("Invalid fixed queue, GPU selection or wall limit.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    deadline = datetime.fromisoformat(deadline)
    if deadline.utcoffset() is None:
        raise ValueError("The allocation deadline must have an explicit timezone.")
    started = time.monotonic()
    children, logs = {}, []
    state = {
        "status": "preflight", "pid": os.getpid(), "jobs": jobs, "completed": {},
        "failed": {}, "pending": [job["key"] for job in jobs], "active": {},
        "started_at": datetime.now(timezone.utc).isoformat(), "deadline_utc": deadline.isoformat(),
        "maximum_seconds": maximum_seconds,
    }
    pending = list(jobs)
    task_index = TaskIndex()

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["elapsed_seconds"] = time.monotonic() - started
        state["pending"] = [job["key"] for job in pending]
        state["active"] = {str(gpu): {"key": job["key"], "pid": child.pid}
                           for gpu, (job, child) in children.items()}
        atomic_json(output / "state.json", state)

    def remaining():
        return min((deadline - datetime.now(timezone.utc)).total_seconds(),
                   maximum_seconds - (time.monotonic() - started))

    def idle(gpu):
        return not subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
             "--format=csv,noheader"], text=True).strip()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        # A preexisting output is preserved. A fresh queue never silently retries
        # a partial feature export or replays benchmark generations.
        for job in jobs:
            if Path(job["output"]).exists():
                raise ValueError("Preserve existing measurement outputs; use an explicit continuation.")
        if not all(idle(gpu) for gpu in gpus):
            raise RuntimeError("Requested GPUs are occupied; existing compute must remain untouched.")
        state["status"] = "running"
        save()
        while pending or children:
            if remaining() <= 30:
                state["status"] = "allocation_limit_preserve_partial"
                break
            for gpu, (job, child) in list(children.items()):
                result = child.poll()
                if result is None:
                    continue
                del children[gpu]
                if result:
                    state["failed"][job["key"]] = {"returncode": result}
                else:
                    try:
                        state["completed"][job["key"]] = verify_completion(job, task_index)
                    except Exception as error:
                        state["failed"][job["key"]] = {"verification_error": repr(error)}
                save()
            for gpu in gpus:
                if gpu in children or not pending:
                    continue
                ready = next((job for job in pending if remaining() >= job["minimum_seconds"]), None)
                if ready is None:
                    continue
                if not idle(gpu):
                    raise RuntimeError("An unowned GPU process appeared; preserve all outputs.")
                log = (output / (ready["key"] + ".log")).open("x")
                logs.append(log)
                child = subprocess.Popen(
                    ready["command"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={**os.environ, "PYTHONPATH": ready["source"], "CUDA_VISIBLE_DEVICES": str(gpu),
                         "HF_HOME": hf_home, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                         "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
                )
                pending.remove(ready)
                children[gpu] = (ready, child)
                save()
            if not children and pending:
                state["status"] = "insufficient_time_preserve_pending"
                break
            if pending or children:
                time.sleep(5)
                save()
        else:
            state["status"] = ("completed_queue_with_failures" if state["failed"]
                               else "queue_generation_complete_independent_audits_pending")
    except BaseException as error:
        state.update(status="stopped_preserve_outputs", error=repr(error))
        raise
    finally:
        for job, child in children.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                state.setdefault("interrupted", []).append(job["key"])
        for log in logs:
            log.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        children.clear()
        save()
    return state
