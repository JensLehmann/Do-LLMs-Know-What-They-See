"""Run the approved pilot on an already allocated single GPU node.

The deadline must reflect the existing allocation, not the time this script starts.
This runner does not reserve nodes, publish artifacts, or start confirmatory work.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .__main__ import load_design
from .io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from .prompts import unit_tasks
from .provenance import environment_record, source_snapshot


def remaining_seconds(deadline: str, now: datetime | None = None) -> float:
    parsed = datetime.fromisoformat(deadline.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Allocation deadline must include its timezone.")
    return (parsed - (now or datetime.now(timezone.utc))).total_seconds()


def run_bounded(command: list[str], log_path: Path, timeout: float) -> None:
    if timeout <= 0:
        raise ValueError("No allocated execution time remains.")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(f"Deadline reached; stopped step. See {log_path}") from None
    if code:
        raise RuntimeError(f"Step exited with code {code}; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--controls", type=Path, required=True, help="Frozen controls tasks.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True, help="Conservative expiry of the existing node")
    parser.add_argument("--world-size", type=int, default=8)
    args = parser.parse_args()
    if remaining_seconds(args.deadline_utc) < 7200:
        raise SystemExit("Less than two hours remain; do not start this pilot matrix.")
    import torch
    if args.world_size != 8 or torch.cuda.device_count() != 8:
        raise SystemExit("The approved runner requires the allocated eight-GPU node.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot") for u in units):
        raise SystemExit("This runner is restricted to the separate 192-unit pilot.")
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = source_snapshot()
    manifest = {
        "schema": 1, "status": "running", "deadline_utc": args.deadline_utc,
        "design_sha256": file_digest(args.design / "manifest.json"),
        "controls_sha256": file_digest(args.controls), "source_snapshot": snapshot,
        "world_size": args.world_size, "environment": environment_record(),
    }
    path = args.output / "pilot-run.json"
    if path.exists():
        previous = read_json(path)
        if {k: v for k, v in previous.items() if k != "status"} != \
                {k: v for k, v in manifest.items() if k != "status"}:
            raise SystemExit("Existing pilot has different source, data, environment, or allocation.")
    atomic_json(path, manifest)
    python = [sys.executable, "-m"]

    def step(name: str, command: list[str], artifact: Path, limit_hours: float):
        marker = args.output / "steps" / f"{name}.json"
        if marker.exists():
            prior = read_json(marker)
            if prior["command_sha256"] != digest(command):
                raise RuntimeError(f"Step command changed: {name}")
            if artifact.exists() and prior["artifact_sha256"] == file_digest(artifact):
                return
            raise RuntimeError(f"Completed-step artifact changed: {name}")
        available = remaining_seconds(args.deadline_utc) - 600
        if available < 300:
            raise RuntimeError("Insufficient time before allocation expiry.")
        started = time.monotonic()
        print(f"Starting {name}; {available / 3600:.2f} usable allocation hours remain.", flush=True)
        run_bounded(command, args.output / "logs" / f"{name}.log", min(available, limit_hours * 3600))
        if not artifact.exists():
            raise RuntimeError(f"{name} did not produce its required completion artifact.")
        atomic_json(marker, {"command_sha256": digest(command), "artifact_sha256": file_digest(artifact),
                             "elapsed_seconds": time.monotonic() - started})

    try:
        smoke = args.output / "runtime-validation"
        step("runtime-validation", python + ["exposurelab.smoke", "--output", str(smoke),
                                             "--world-size", "8"], smoke / "report.json", 1)
        if read_json(smoke / "report.json")["status"] != "passed":
            raise RuntimeError("GPU runtime checks did not pass.")
        sources = args.output / "sources"
        step("sources", python + ["exposurelab.sources", "--design", str(args.design),
                                 "--controls", str(args.controls), "--output", str(sources),
                                 "--download-model"], sources / "replay-provenance.json", 1)
        model = read_json(sources / "pins.json")["model"]
        prepared = [args.output / "prepared" / f"run-{run:02d}" for run in range(6)]
        for run, folder in enumerate(prepared):
            step(f"prepare-{run:02d}", python + [
                "exposurelab.prepare", "--design", str(args.design), "--run", str(run),
                "--model", model["repository"], "--revision", model["revision"],
                "--replay", str(sources / "replay.jsonl"),
                "--replay-provenance", str(sources / "replay-provenance.json"),
                "--output", str(folder)], folder / "manifest.json", 1)
        aligned = args.output / "aligned"
        step("align", python + ["exposurelab.alignment", "--prepared", *map(str, prepared),
                               "--output", str(aligned)], aligned / "alignment.json", .5)
        alignment = read_json(aligned / "alignment.json")
        tasks_path = args.output / "pilot-tasks.jsonl"
        expected_tasks = [task for unit in units for task in unit_tasks(unit, design.seed)] + \
            list(read_jsonl(args.controls))
        if not tasks_path.exists():
            write_jsonl(tasks_path, expected_tasks)
        elif list(read_jsonl(tasks_path)) != expected_tasks:
            raise RuntimeError("Frozen pilot tasks were changed.")

        def evaluate(name, checkpoint, revision=None):
            # Each independent shard uses one GPU. Launch in a single bounded group
            # so allocation expiry also stops all evaluation workers.
            folder = args.output / "evaluations" / name
            command = python + ["exposurelab.parallel_evaluate", "--model", str(checkpoint),
                                "--tasks", str(tasks_path), "--output", str(folder),
                                "--devices", str(args.world_size)]
            if revision:
                command += ["--revision", revision]
            step(f"evaluate-{name}", command, folder / "complete.json", 1)

        evaluate("original", model["repository"], model["revision"])
        outcomes = []
        for run in range(7):
            background = run == 6
            name = "background" if background else f"run-{run:02d}"
            learning_rate = 5e-6 if run < 3 or background else 1e-5
            output = args.output / "training" / name
            final = output / "final-model" / "experiment-provenance.json"
            if not final.exists():
                remaining_runs = 7 - run
                # Reserve evaluation/checkpoint time for every remaining run.
                training_hours = min(2.0, (remaining_seconds(args.deadline_utc) / 3600 -
                                          .3 * remaining_runs - .5) / remaining_runs)
                if training_hours < .25:
                    raise RuntimeError("Insufficient allocated time for remaining training runs.")
                command = python + ["torch.distributed.run", "--standalone", "--nproc_per_node=8",
                                    "-m", "exposurelab.train", "--prepared",
                                    str(aligned / f"run-{0 if background else run:02d}"),
                                    "--output", str(output), "--learning-rate", str(learning_rate),
                                    "--seed", str(202610251 + run % 3),
                                    "--total-packs", str(alignment["total_packs"]),
                                    "--max-hours", str(training_hours)]
                if background:
                    command += ["--background-only"]
                latest = output / "latest.json"
                if latest.exists():
                    command += ["--resume", read_json(latest)["checkpoint"]]
                run_bounded(command, args.output / "logs" / f"train-{name}.log",
                            min(remaining_seconds(args.deadline_utc) - 600,
                                (training_hours + .25) * 3600))
                if not final.exists():
                    raise RuntimeError(f"{name} saved a partial run; inspect throughput before resuming.")
            if read_json(final)["status"] != "complete":
                raise RuntimeError(f"{name} did not complete its exposure schedule.")
            evaluate(name, final.parent)
            outcomes.append({"name": name, "run": None if background else run,
                             "learning_rate": learning_rate,
                             "model_provenance_sha256": file_digest(final)})
        atomic_json(args.output / "measurements.json", {
            "status": "scalar_measurements_complete", "runs": outcomes,
            "remaining_before_confirmation": [
                "Inspect acquisition, label validity, instruction retention, and runtime.",
                "Extract representations and run the probe/likelihood controls.",
                "Simulate power and precision, write the pilot report, and freeze the protocol.",
            ],
        })
        atomic_json(path, {**manifest, "status": "scalar_measurements_complete"})
    except Exception:
        atomic_json(path, {**manifest, "status": "stopped_before_completion"})
        raise


if __name__ == "__main__":
    main()
