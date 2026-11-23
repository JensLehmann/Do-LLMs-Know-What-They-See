"""One prospective pilot candidate with more replay and a lower learning rate."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from analysis.adaptive_pilot import assess, link_input
from analysis.dose_pilot import process_matches
from exposurelab.io import atomic_json, file_digest, read_json
from exposurelab.pilot import remaining_seconds
from exposurelab.provenance import source_snapshot


def check_policy(policy):
    expected = {
        "status": "prospective_replay_retention_pilot",
        "assignment_runs": [0, 1, 2],
        "training_seeds": [202610251, 202610252, 202610253],
        "dose_multiplier": 8,
        "replay_ratio": 4,
        "learning_rate": 1e-5,
        "maximum_additional_treatment_runs": 3,
        "maximum_wall_hours": 4,
        "maximum_tokens_per_run": 75_000_000,
    }
    if any(policy.get(key) != value for key, value in expected.items()):
        raise ValueError("Unexpected scientific or resource envelope.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial-pilot", "initial-design", "predecessor", "policy",
                 "selection-policy", "tasks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    policy, selection = read_json(args.policy), read_json(args.selection_policy)
    check_policy(policy)
    snapshot = source_snapshot()
    for path, key in {
        args.predecessor / "state.json": "predecessor_state_sha256",
        args.initial_design / "manifest.json": "initial_design_sha256",
        args.initial_design / "units.jsonl": "initial_units_sha256",
        args.predecessor / "sources/replay.jsonl": "replay_sha256",
        args.predecessor / "sources/replay-provenance.json": "replay_provenance_sha256",
        args.selection_policy: "selection_policy_sha256",
        args.tasks: "tasks_sha256",
        Path(__file__): "runner_sha256",
        Path(__file__).with_name("compact_replay.py"): "rendering_processor_sha256",
    }.items():
        if file_digest(path) != policy[key]:
            raise ValueError(f"Recorded pilot input changed: {path}")
    if snapshot["sha256"] != policy["scientific_source_sha256"]:
        raise ValueError("Pilot source differs from the recorded revision.")
    previous = read_json(args.predecessor / "state.json")
    if (previous["status"] != "repair_instrument_failure_requires_investigation"
            or process_matches(previous["pid"], "analysis.repaired_pilot")
            or any(row["candidate_pass"] for row in previous["assessments"])):
        raise ValueError("Expected a completed, failed predecessor.")
    if subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                      check=True, capture_output=True, text=True).stdout.strip():
        raise ValueError("GPU jobs remain active.")
    if args.output.exists():
        raise ValueError("Existing attempt; inspect rather than relaunch.")
    args.output.mkdir(parents=True)
    started = time.monotonic()
    state = {
        "status": "preparing", "pid": os.getpid(), "assessments": [],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": file_digest(args.policy),
    }
    atomic_json(args.output / "provenance.json", {
        "policy_sha256": file_digest(args.policy), "scientific_source": snapshot,
        "deadline_utc": args.deadline_utc,
        "analysis_source_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("retention_pilot.py", "compact_replay.py", "adaptive_pilot.py",
                         "pilot_report.py", "crossed_intervals.py")
        },
    })

    def save():
        atomic_json(args.output / "state.json", state)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def step(command, name):
        available = min(remaining_seconds(args.deadline_utc) - 600,
                        policy["maximum_wall_hours"] * 3600 - (time.monotonic() - started))
        if available < 600:
            raise TimeoutError("Insufficient time within the recorded pilot envelope.")
        log = args.output / "logs" / (name + ".log")
        log.parent.mkdir(exist_ok=True)
        with log.open("x") as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if child.wait(timeout=min(5400, available)):
                    raise RuntimeError(f"Pilot step failed; inspect {log}")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()

    save()
    python = [sys.executable, "-m"]
    try:
        link_input(args.predecessor / "sources", args.output / "sources")
        link_input(args.initial_pilot / "instrument-v2/evaluations/original",
                   args.output / "evaluations/original")
        pins = read_json(args.output / "sources/pins.json")["model"]
        design, prepared = args.output / "design", []
        for run in policy["assignment_runs"]:
            step(python + [
                "analysis.compact_replay", "render", "--initial-design", str(args.initial_design),
                "--multiplier", str(policy["dose_multiplier"]), "--run", str(run),
                "--output", str(design),
            ], f"render-{run:02d}")
            folder = args.output / "prepared" / f"run-{run:02d}"
            step(python + [
                "exposurelab.prepare", "--design", str(design), "--run", str(run),
                "--model", pins["repository"], "--revision", pins["revision"],
                "--replay", str(args.output / "sources/replay.jsonl"),
                "--replay-provenance", str(args.output / "sources/replay-provenance.json"),
                "--replay-ratio", str(policy["replay_ratio"]), "--output", str(folder),
            ], f"prepare-{run:02d}")
            prepared.append(folder)
        atomic_json(args.output / "pilot-run.json", {
            "status": "replay_retention_pilot", "source_snapshot": snapshot,
            "design_sha256": file_digest(design / "manifest.json"),
            "policy_sha256": file_digest(args.policy),
        })
        aligned = args.output / "aligned"
        step(python + ["exposurelab.alignment", "--prepared", *map(str, prepared),
                       "--output", str(aligned)], "align")
        alignment = read_json(aligned / "alignment.json")
        if alignment["nonpadding_tokens"] > policy["maximum_tokens_per_run"]:
            raise ValueError("Prepared token count exceeds the recorded limit.")
        state.update(alignment_tokens=alignment["nonpadding_tokens"],
                     alignment_packs=alignment["total_packs"])
        for run, seed in zip(policy["assignment_runs"], policy["training_seeds"], strict=True):
            name = f"run-{run:02d}"
            training = args.output / "training" / name
            state.update(status="training_candidate", run=run)
            save()
            step(python + [
                "torch.distributed.run", "--standalone", "--nproc_per_node=8", "-m",
                "exposurelab.train", "--prepared", str(aligned / name), "--output", str(training),
                "--learning-rate", str(policy["learning_rate"]), "--seed", str(seed),
                "--total-packs", str(alignment["total_packs"]), "--max-hours", "1.25",
            ], "train-" + name)
            final = training / "final-model"
            if read_json(final / "experiment-provenance.json")["status"] != "complete":
                raise ValueError("Partial training is ineligible for assessment.")
            state["status"] = "evaluating_candidate"
            save()
            step(python + [
                "exposurelab.parallel_evaluate", "--model", str(final),
                "--tasks", str(args.tasks), "--output", str(args.output / "evaluations" / name),
                "--devices", "8",
            ], "evaluate-" + name)
        result = assess(args.output, design, args.tasks, args.output / "evaluations",
                        policy["learning_rate"], policy["assignment_runs"], selection)
        result.update(dose_multiplier=policy["dose_multiplier"], replay_ratio=policy["replay_ratio"])
        atomic_json(args.output / "assessment.json", result)
        state["assessments"].append(result)
        state.update(
            status="retention_candidate_passed" if result["candidate_pass"]
                   else "retention_candidate_failed_requires_investigation",
            finished_at=datetime.now(timezone.utc).isoformat(),
            remaining=policy["remaining_after_assessment"],
        )
        save()
    except BaseException as error:
        state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}",
                     stopped_at=datetime.now(timezone.utc).isoformat())
        save()
        raise


if __name__ == "__main__":
    main()
