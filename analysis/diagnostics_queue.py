"""Run one pilot diagnostic worker per GPU after instrument validation exits."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from analysis.pilot_report import verify_exposure
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl
from exposurelab.pilot import remaining_seconds
from exposurelab.provenance import source_snapshot


def verified_complete(folder, tasks, identity):
    path = folder / "complete.json"
    if not path.exists():
        return False
    complete = read_json(path)
    metadata = read_json(folder / "metadata.json")
    if (complete["status"] != "complete" or metadata["model"] != identity or
            metadata["tasks_sha256"] != file_digest(tasks) or
            metadata["analysis_source_sha256"] != file_digest(
                Path(__file__).with_name("checkpoint_diagnostics.py")) or
            complete["metadata_sha256"] != digest(metadata) or
            complete["scores_sha256"] != file_digest(folder / "scores.jsonl")):
        raise RuntimeError("Diagnostic completion provenance differs.")
    expected_ids = [row["task_id"] for row in read_jsonl(tasks)]
    observed_ids = [row["task_id"] for row in read_jsonl(folder / "scores.jsonl")]
    if observed_ids != expected_ids or complete["tasks"] != len(expected_ids):
        raise RuntimeError("Diagnostic task coverage differs.")
    for name, expected in complete["activation_exports_sha256"].items():
        export = folder / name
        record = read_json(export / "metadata.json")
        if (file_digest(export / "metadata.json") != expected or
                file_digest(export / "features.npz") != record["features_sha256"] or
                file_digest(export / "rows.jsonl") != record["rows_sha256"]):
            raise RuntimeError("Activation export integrity check failed.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--instrument-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if source_snapshot() != read_json(args.pilot / "pilot-run.json")["source_snapshot"]:
        raise SystemExit("The frozen scientific source differs.")
    state = {"status": "waiting_for_instrument", "pid": os.getpid(),
             "started_at": datetime.now(timezone.utc).isoformat(),
             "deadline_utc": args.deadline_utc, "tasks_sha256": file_digest(args.tasks),
             "source_sha256": file_digest(Path(__file__))}
    state_path = args.output / "queue.json"
    if state_path.exists():
        prior = read_json(state_path)
        if any(prior[k] != state[k] for k in ("tasks_sha256", "source_sha256")):
            raise SystemExit("An existing diagnostic queue has different provenance.")
    atomic_json(state_path, state)
    children, logs = [], []
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while True:
            if remaining_seconds(args.deadline_utc) < 1800:
                raise RuntimeError("Too little allocation time remains for diagnostics.")
            before = read_json(args.instrument_results / "queue.json")
            command_file = Path(f"/proc/{before['pid']}/cmdline")
            command = command_file.read_bytes() if command_file.exists() else b""
            if command and b"analysis.instrument_queue" not in command:
                raise RuntimeError("The predecessor PID was reused.")
            if not command:
                if before["status"] != "complete":
                    raise RuntimeError("Instrument validation stopped; inspect before running GPUs.")
                if file_digest(args.instrument_results / "report.json") != before["report_sha256"]:
                    raise RuntimeError("Instrument report changed after completion.")
                break
            time.sleep(30)
        pins = read_json(args.pilot / "sources/pins.json")["model"]
        names = ["original", *[f"run-{i:02d}" for i in range(6)], "background"]
        state["status"] = "running"
        atomic_json(state_path, state)
        identities = {}
        for device, name in enumerate(names):
            folder = args.output / name
            if name == "original":
                model, revision, run = pins["repository"], pins["revision"], 0
                identity = {"model": model, "revision": revision}
            else:
                model, revision = str(args.pilot / "training" / name / "final-model"), None
                run = 0 if name == "background" else int(name[-2:])
                identity, _ = verify_exposure(args.pilot, name)
            identities[name] = identity
            if verified_complete(folder, args.tasks, identity):
                continue
            command = [
                sys.executable, "-m", "analysis.checkpoint_diagnostics",
                "--model", model, "--design", str(args.design), "--run", str(run),
                "--tasks", str(args.tasks), "--output", str(folder),
                "--device", f"cuda:{device}",
            ]
            if revision:
                command += ["--revision", revision]
            log = (args.output / f"{name}.log").open("a")
            logs.append(log)
            children.append((name, subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)))
        while any(child.poll() is None for _, child in children):
            failed = [(name, child.returncode) for name, child in children
                      if child.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Diagnostic worker failed: {failed}")
            if remaining_seconds(args.deadline_utc) < 600:
                raise RuntimeError("Allocation deadline reached.")
            time.sleep(10)
        for name in names:
            if not verified_complete(args.output / name, args.tasks, identities[name]):
                raise RuntimeError(f"Missing completed diagnostics for {name}")
        state["status"] = "complete"
        state["models"] = {name: file_digest(args.output / name / "complete.json") for name in names}
        atomic_json(state_path, state)
    except BaseException:
        state["status"] = "stopped_before_completion"
        atomic_json(state_path, state)
        raise
    finally:
        for _, child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
