"""Run the independent 13B format check after a named pilot releases GPUs."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from exposurelab.io import atomic_json, file_digest, read_json
from exposurelab.pilot import remaining_seconds

TERMINAL = {
    "dose_candidate_passed",
    "dose_instrument_failure_requires_investigation",
    "no_dose_passed_requires_new_pilot_policy",
}


def live(pid, module):
    try:
        return module.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dose-pilot", "models", "tasks", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--predecessor-module", default="analysis.dose_pilot")
    parser.add_argument("--predecessor-terminal", action="append")
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    if args.output.exists():
        raise SystemExit("Existing format queue; inspect rather than duplicate it.")
    if file_digest(args.tasks) != policy["tasks_sha256"]:
        raise ValueError("Frozen format tasks changed.")
    args.output.mkdir(parents=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "status": "waiting_for_predecessor", "pid": os.getpid(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": file_digest(args.policy),
        "queue_sha256": file_digest(Path(__file__)),
        "predecessor_module": args.predecessor_module,
        "predecessor_terminal_states": sorted(args.predecessor_terminal or TERMINAL),
    }
    children, logs = [], []

    def save():
        atomic_json(args.output / "state.json", state)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    save()
    try:
        started_wait = time.monotonic()
        while True:
            predecessor = read_json(args.dose_pilot / "state.json")
            if not live(predecessor["pid"], args.predecessor_module):
                if predecessor["status"] not in state["predecessor_terminal_states"]:
                    raise RuntimeError("Predecessor stopped without a scientific terminal assessment.")
                break
            if (time.monotonic() - started_wait > policy["resource_limits"]["maximum_wait_seconds"]
                    or remaining_seconds(args.deadline_utc) < 4200):
                raise TimeoutError("Bounded wait or allocation deadline reached.")
            time.sleep(10)
        active = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            check=True, capture_output=True, text=True).stdout.strip()
        if active:
            raise RuntimeError("GPU processes remain; do not overlap the format check.")
        state.update(status="evaluating_formats",
                     predecessor_state_sha256=file_digest(args.dose_pilot / "state.json"),
                     evaluation_started_at=datetime.now(timezone.utc).isoformat())
        started_evaluation = time.monotonic()
        for device, model in enumerate(policy["models"]):
            stage = model["stage"]
            log = (args.output / f"{stage}.log").open("x")
            logs.append(log)
            env = {
                **os.environ, "CUDA_VISIBLE_DEVICES": str(device),
                "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            }
            command = [
                sys.executable, "-u", "-m", "natural.format_pilot", "evaluate",
                "--stage", stage, "--models", str(args.models), "--tasks", str(args.tasks),
                "--policy", str(args.policy), "--output", str(args.output / stage),
            ]
            child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append(child)
        state["worker_pids"] = [child.pid for child in children]
        save()
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError("A checkpoint-format worker failed; inspect its stage log.")
            if (time.monotonic() - started_evaluation > policy["resource_limits"]["maximum_evaluation_seconds"]
                    or remaining_seconds(args.deadline_utc) < 600):
                raise TimeoutError("Bounded format-evaluation deadline reached.")
            time.sleep(10)
        if any(child.returncode for child in children):
            raise RuntimeError("A checkpoint-format worker failed.")
        subprocess.run([
            sys.executable, "-m", "natural.format_pilot", "report", "--root", str(args.output),
            "--policy", str(args.policy), "--tasks", str(args.tasks),
            "--output", str(args.output / "report.json"),
        ], check=True, timeout=60)
        state.update(status="format_panel_complete",
                     report_sha256=file_digest(args.output / "report.json"),
                     finished_at=datetime.now(timezone.utc).isoformat())
        save()
    except BaseException as error:
        state.update(status="stopped_with_error", error=f"{type(error).__name__}: {error}",
                     stopped_at=datetime.now(timezone.utc).isoformat())
        save()
        raise
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
