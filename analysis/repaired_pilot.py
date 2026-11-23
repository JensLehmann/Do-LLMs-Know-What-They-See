"""Bounded pilot revision after the recorded dose/instrument failure."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from analysis.adaptive_pilot import assess, link_input
from analysis.dose_pilot import next_action, process_matches
from exposurelab.io import atomic_json, file_digest, read_json
from exposurelab.pilot import remaining_seconds
from exposurelab.provenance import source_snapshot


def check_policy(policy):
    if (policy["status"] != "prospective_compact_replay_pilot_repair"
            or policy["multipliers_in_order"] != [4, 8]
            or policy["assignment_runs"] != [0, 1, 2]
            or policy["training_seeds"] != [202610251, 202610252, 202610253]
            or policy["learning_rate"] != 3e-5
            or policy["maximum_additional_treatment_runs"] != 6
            or policy["maximum_wall_hours"] != 4
            or policy["maximum_tokens_per_run"] != 32_000_000):
        raise ValueError("Unexpected scientific or resource envelope.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial-pilot", "initial-design", "dose-predecessor", "replay-audit",
                 "policy", "selection-policy", "tasks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    policy, selection = read_json(args.policy), read_json(args.selection_policy)
    check_policy(policy)
    snapshot = source_snapshot()
    for path, key in {
        args.dose_predecessor / "state.json": "predecessor_state_sha256",
        args.initial_design / "manifest.json": "initial_design_sha256",
        args.initial_design / "units.jsonl": "initial_units_sha256",
        args.initial_pilot / "sources/replay.jsonl": "parent_replay_sha256",
        args.replay_audit: "replay_audit_sha256",
        args.selection_policy: "selection_policy_sha256",
        args.tasks: "tasks_sha256",
        Path(__file__).with_name("compact_replay.py"): "rendering_processor_sha256",
    }.items():
        if file_digest(path) != policy[key]:
            raise ValueError(f"Recorded repair input changed: {path}")
    if snapshot["sha256"] != policy["scientific_source_sha256"]:
        raise ValueError("Frozen training source changed.")
    prior = read_json(args.dose_predecessor / "state.json")
    if (prior["status"] != "dose_instrument_failure_requires_investigation"
            or process_matches(prior["pid"], "analysis.dose_pilot")
            or any(row["candidate_pass"] for row in prior["assessments"])):
        raise ValueError("The specified predecessor is not a completed failed dose pilot.")
    if subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                      check=True, capture_output=True, text=True).stdout.strip():
        raise ValueError("GPU jobs remain active; do not overlap training.")
    if args.output.exists():
        raise ValueError("Existing repair attempt; inspect rather than resetting its clock.")
    args.output.mkdir(parents=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic_json(args.output / "provenance.json", {
        "policy_sha256": file_digest(args.policy), "scientific_source": snapshot,
        "deadline_utc": args.deadline_utc,
        "analysis_source_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("repaired_pilot.py", "compact_replay.py", "adaptive_pilot.py",
                         "dose_pilot.py", "pilot_report.py", "pilot_uncertainty.py",
                         "crossed_intervals.py")
        },
    })
    state = {"status": "preparing_replay", "pid": os.getpid(), "assessments": [],
             "started_at": datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()

    def save():
        atomic_json(args.output / "state.json", state)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    save()

    def step(command, log):
        available = min(remaining_seconds(args.deadline_utc) - 600,
                        3600 * policy["maximum_wall_hours"] - (time.monotonic() - started))
        if available < 600:
            raise TimeoutError("Insufficient time in the approved repair envelope.")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("x") as target:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=target,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if child.wait(timeout=min(5400, available)):
                    raise RuntimeError(f"Repair step failed; inspect {log}")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()

    python = [sys.executable, "-m"]
    try:
        pins = read_json(args.initial_pilot / "sources/pins.json")["model"]
        replay = args.output / "sources"
        step(python + [
            "analysis.compact_replay", "replay",
            "--source", str(args.initial_pilot / "sources/replay.jsonl"),
            "--provenance", str(args.initial_pilot / "sources/replay-provenance.json"),
            "--model", pins["repository"], "--revision", pins["revision"], "--output", str(replay),
        ], args.output / "logs/replay.log")
        link_input(args.initial_pilot / "sources/pins.json", replay / "pins.json")
        for multiplier in policy["multipliers_in_order"]:
            root = args.output / f"compact-{multiplier}x"
            root.mkdir()
            design = root / "design"
            link_input(replay, root / "sources")
            link_input(args.initial_pilot / "instrument-v2/evaluations/original",
                       root / "evaluations/original")
            state.update(status="preparing_candidate", multiplier=multiplier)
            save()
            prepared = []
            for run in policy["assignment_runs"]:
                step(python + [
                    "analysis.compact_replay", "render", "--initial-design", str(args.initial_design),
                    "--multiplier", str(multiplier), "--run", str(run), "--output", str(design),
                ], root / "logs" / f"render-{run:02d}.log")
                folder = root / "prepared" / f"run-{run:02d}"
                step(python + [
                    "exposurelab.prepare", "--design", str(design), "--run", str(run),
                    "--model", pins["repository"], "--revision", pins["revision"],
                    "--replay", str(replay / "replay.jsonl"),
                    "--replay-provenance", str(replay / "replay-provenance.json"), "--output", str(folder),
                ], root / "logs" / f"prepare-{run:02d}.log")
                prepared.append(folder)
            atomic_json(root / "pilot-run.json", {
                "status": "compact_replay_pilot", "source_snapshot": snapshot,
                "design_sha256": file_digest(design / "manifest.json"),
                "repair_policy_sha256": file_digest(args.policy), "multiplier": multiplier,
            })
            aligned = root / "aligned"
            step(python + ["exposurelab.alignment", "--prepared", *map(str, prepared),
                           "--output", str(aligned)], root / "logs/align.log")
            alignment = read_json(aligned / "alignment.json")
            if alignment["nonpadding_tokens"] > policy["maximum_tokens_per_run"]:
                raise ValueError("Prepared token budget exceeds the recorded repair ceiling.")
            for run, seed in zip(policy["assignment_runs"], policy["training_seeds"], strict=True):
                name = f"run-{run:02d}"
                training = root / "training" / name
                state.update(status="training_candidate", run=run,
                             alignment_tokens=alignment["nonpadding_tokens"],
                             alignment_packs=alignment["total_packs"])
                save()
                step(python + [
                    "torch.distributed.run", "--standalone", "--nproc_per_node=8", "-m",
                    "exposurelab.train", "--prepared", str(aligned / name), "--output", str(training),
                    "--learning-rate", str(policy["learning_rate"]), "--seed", str(seed),
                    "--total-packs", str(alignment["total_packs"]), "--max-hours", "1.5",
                ], root / "logs" / f"train-{name}.log")
                final = training / "final-model"
                if read_json(final / "experiment-provenance.json")["status"] != "complete":
                    raise ValueError("Partial training cannot enter the acquisition assessment.")
                state["status"] = "evaluating_candidate"
                save()
                step(python + [
                    "exposurelab.parallel_evaluate", "--model", str(final), "--tasks", str(args.tasks),
                    "--output", str(root / "evaluations" / name), "--devices", "8",
                ], root / "logs" / f"evaluate-{name}.log")
                print(f"Completed compact {multiplier}x / {name}.", flush=True)
            result = assess(root, design, args.tasks, root / "evaluations",
                            policy["learning_rate"], policy["assignment_runs"], selection)
            result["dose_multiplier"] = multiplier
            atomic_json(root / "assessment.json", result)
            state["assessments"].append(result)
            action = next_action(result)
            if action == "select":
                state.update(status="repair_candidate_passed", selected_root=str(root),
                             selected_multiplier=multiplier, selected_learning_rate=policy["learning_rate"],
                             remaining=policy["remaining_after_selection"],
                             finished_at=datetime.now(timezone.utc).isoformat())
                save()
                return
            if action == "stop_for_instrument_failure":
                state.update(status="repair_instrument_failure_requires_investigation",
                             finished_at=datetime.now(timezone.utc).isoformat())
                save()
                return
            save()
        state.update(status="no_repair_candidate_passed_requires_new_policy",
                     finished_at=datetime.now(timezone.utc).isoformat())
        save()
    except BaseException as error:
        state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}",
                     stopped_at=datetime.now(timezone.utc).isoformat())
        save()
        raise


if __name__ == "__main__":
    main()
