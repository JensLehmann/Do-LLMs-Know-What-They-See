"""Validate a frozen pilot instrument after the existing GPU matrix completes.

This single-node follow-up consumes the existing reservation only. A file lock,
parent-process check, and matrix completion marker prevent overlapping GPU jobs.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import sys
import time

from analysis.pilot_report import build_report, verify_exposure, verify_predictions
from exposurelab.io import atomic_json, file_digest, read_json
from exposurelab.pilot import remaining_seconds, run_bounded
from exposurelab.provenance import source_snapshot


def parent_running(pid):
    path = Path(f"/proc/{pid}/cmdline")
    if not path.exists():
        return False
    command = path.read_bytes().replace(b"\0", b" ").decode()
    if not command:  # A reaped child's zombie cannot own GPU work.
        return False
    if "exposurelab.pilot" not in command:
        raise RuntimeError("The recorded matrix PID was reused by an unrelated process.")
    return True


def ready(status, measurements, parent_alive):
    if parent_alive:
        return False
    if status != "scalar_measurements_complete":
        raise RuntimeError("Matrix stopped without completion; inspect before using its GPUs.")
    if measurements.get("status") != "scalar_measurements_complete":
        raise RuntimeError("Matrix completion manifest is absent or incomplete.")
    names = [row["name"] for row in measurements["runs"]]
    if sorted(names) != sorted([f"run-{i:02d}" for i in range(6)] + ["background"]):
        raise RuntimeError("Expected exactly six pilot models and one background control.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--instrument", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-pid", type=int, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pilot = read_json(args.pilot / "pilot-run.json")
    instrument = read_json(args.instrument / "manifest.json")
    tasks = args.instrument / "tasks.jsonl"
    if (source_snapshot() != pilot["source_snapshot"] or
            instrument["design_sha256"] != file_digest(args.design / "manifest.json") or
            instrument["tasks_sha256"] != file_digest(tasks)):
        raise SystemExit("Source or frozen-instrument provenance differs.")
    state = {
        "status": "waiting_for_matrix", "pid": os.getpid(),
        "matrix_pid": args.wait_for_pid, "deadline_utc": args.deadline_utc,
        "instrument_sha256": file_digest(args.instrument / "manifest.json"),
        "source_sha256": file_digest(Path(__file__)),
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    state_path = args.output / "queue.json"
    previous = read_json(state_path) if state_path.exists() else None
    if previous and (previous["instrument_sha256"] != state["instrument_sha256"] or
                     previous["source_sha256"] != state["source_sha256"]):
        raise SystemExit("An existing queue has different source or instrument provenance.")
    atomic_json(state_path, state)
    try:
        while True:
            if remaining_seconds(args.deadline_utc) < 1200:
                raise RuntimeError("Insufficient time remains in the existing allocation.")
            pilot = read_json(args.pilot / "pilot-run.json")
            manifest = args.pilot / "measurements.json"
            measurements = read_json(manifest) if manifest.exists() else {}
            if ready(pilot["status"], measurements, parent_running(args.wait_for_pid)):
                break
            time.sleep(30)
        # No other GPU task is started by this queue until the matrix has exited.
        state["status"] = "evaluating"
        atomic_json(state_path, state)
        pins = read_json(args.pilot / "sources/pins.json")["model"]
        names = ["original", *[f"run-{i:02d}" for i in range(6)], "background"]
        for name in names:
            folder = args.output / "evaluations" / name
            if name == "original":
                model, revision = pins["repository"], pins["revision"]
                identity = {"model": model, "revision": revision}
            else:
                model = str(args.pilot / "training" / name / "final-model")
                revision = None
                identity, _ = verify_exposure(args.pilot, name)
            if (folder / "complete.json").exists():
                verify_predictions(folder, tasks, identity)
                continue
            available = remaining_seconds(args.deadline_utc) - 600
            if available < 300:
                raise RuntimeError("Allocation deadline is too close for another evaluation.")
            print(f"Evaluating {name} with the frozen revised instrument.", flush=True)
            command = [
                sys.executable, "-m", "exposurelab.parallel_evaluate",
                "--model", model, "--tasks", str(tasks), "--output", str(folder),
                "--devices", "8",
            ]
            if revision:
                command += ["--revision", revision]
            run_bounded(command, args.output / "logs" / f"{name}.log", min(2700, available))
            verify_predictions(folder, tasks, identity)
            state["last_completed_model"] = name
            atomic_json(state_path, state)
        report = args.output / "report.json"
        if not report.exists():
            atomic_json(report, build_report(args.pilot, args.design, tasks,
                                            args.output / "evaluations"))
        uncertainty = args.output / "uncertainty.json"
        if not uncertainty.exists():
            run_bounded([
                sys.executable, "-m", "analysis.pilot_uncertainty",
                "--pilot", str(args.pilot), "--design", str(args.design),
                "--tasks", str(tasks), "--evaluations", str(args.output / "evaluations"),
                "--output", str(uncertainty),
            ], args.output / "logs/uncertainty.log",
                min(1800, remaining_seconds(args.deadline_utc) - 600))
        state.update(status="complete", report_sha256=file_digest(report),
                     uncertainty_sha256=file_digest(uncertainty))
        atomic_json(state_path, state)
    except BaseException:
        state["status"] = "stopped_before_completion"
        atomic_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
