"""Execute a finite pilot dose follow-up without modifying frozen training code."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from analysis.adaptive_pilot import assess, link_input
from exposurelab.__main__ import load_design
from exposurelab.design import Design, design_manifest, generate_units
from exposurelab.io import atomic_json, file_digest, read_json, write_jsonl
from exposurelab.pilot import remaining_seconds
from exposurelab.provenance import source_snapshot


def scaled_design(base, units, multiplier, expected):
    if (base.name != "pilot" or base.units != 192 or multiplier not in (2, 4)
            or base.entity_doses != (64, 256) or base.fact_doses != (0, 4, 16)
            or base.pair_dose != 16):
        raise ValueError("Only the recorded original pilot can be scaled.")
    values = {
        "entity_doses": [x * multiplier for x in base.entity_doses],
        "fact_doses": [x * multiplier for x in base.fact_doses],
        "pair_dose": base.pair_dose * multiplier,
    }
    if values != expected:
        raise ValueError("Dose multiplier differs from the recorded policy.")
    design = Design.from_dict({**asdict(base), **values})
    if generate_units(design) != units:
        raise ValueError("Dose adaptation changed pilot entities, answers or splits.")
    return design


def next_action(result):
    if result["candidate_pass"]:
        return "select"
    if not result["instrument_pass"]:
        return "stop_for_instrument_failure"
    if result["acquisition_pass"]:
        raise ValueError("An acquisition and instrument pass must select the candidate.")
    return "advance_if_prespecified"


def process_matches(pid, module):
    try:
        return module.encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial-pilot", "initial-design", "adaptive", "control-predecessor",
                 "policy", "selection-policy", "tasks", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    policy, selection = read_json(args.policy), read_json(args.selection_policy)
    snapshot = source_snapshot()
    files = {
        args.adaptive / "state.json": "predecessor_state_sha256",
        args.initial_design / "manifest.json": "initial_design_sha256",
        args.initial_design / "units.jsonl": "initial_units_sha256",
        args.selection_policy: "selection_policy_sha256",
        args.tasks: "tasks_sha256",
    }
    if policy["status"] != "prospective_pilot_dose_followup":
        raise SystemExit("Expected the recorded dose policy.")
    for path, key in files.items():
        if file_digest(path) != policy[key]:
            raise SystemExit(f"Recorded input changed: {path}")
    if snapshot["sha256"] != policy["scientific_source_sha256"]:
        raise SystemExit("Frozen scientific source changed.")
    predecessor = read_json(args.adaptive / "state.json")
    control = read_json(args.control_predecessor / "followup-state.json")
    if (predecessor["status"] != "no_candidate_passed_requires_new_pilot_policy"
            or any(row["candidate_pass"] for row in predecessor["assessments"])
            or control["status"] != "no_control_run_without_selected_treatment"
            or process_matches(predecessor["pid"], "analysis.adaptive_pilot")
            or process_matches(control["pid"], "analysis.control_followup")):
        raise SystemExit("Predecessors have not finished the required failure assessment.")
    rate = policy["learning_rate"]
    stable = [row for row in predecessor["assessments"] if row["learning_rate"] == rate]
    if len(stable) != 1 or not stable[0]["instrument_pass"]:
        raise SystemExit("Proposed rate lacks the recorded instrument-retention evidence.")
    if (policy["multipliers_in_order"] != [2, 4] or policy["assignment_runs"] != [0, 1, 2]
            or len(policy["training_seeds"]) != 3
            or policy["maximum_additional_treatment_runs"] != 6):
        raise SystemExit("Unexpected pilot resource or replication envelope.")
    active = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        check=True, capture_output=True, text=True).stdout.strip()
    if active:
        raise SystemExit("GPU processes remain active; no overlapping launch.")
    base, units = load_design(args.initial_design)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    provenance = {
        "policy_sha256": file_digest(args.policy), "scientific_source": snapshot,
        "analysis_source_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("dose_pilot.py", "adaptive_pilot.py", "pilot_report.py",
                         "pilot_uncertainty.py", "crossed_intervals.py")
        },
        "deadline_utc": args.deadline_utc,
    }
    prior = args.output / "provenance.json"
    if prior.exists() and read_json(prior) != provenance:
        raise SystemExit("Existing follow-up uses different inputs or code.")
    atomic_json(prior, provenance)
    # A deliberate restart cannot silently reset the six-hour envelope.
    state_path = args.output / "state.json"
    if state_path.exists():
        raise SystemExit("Inspect any existing attempt and resume explicitly; do not reset its clock.")
    state = {"status": "preparing", "pid": os.getpid(), "assessments": [],
             "started_at": datetime.now(timezone.utc).isoformat()}
    started = time.monotonic()
    def save():
        atomic_json(state_path, state)
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    python = [sys.executable, "-m"]
    def step(command, log, limit=7200):
        available = min(remaining_seconds(args.deadline_utc) - 600,
                        policy["maximum_wall_hours"] * 3600 - (time.monotonic() - started))
        if available < 600:
            raise RuntimeError("Insufficient time in the approved execution envelope.")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as output:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if child.wait(timeout=min(limit, available)):
                    raise RuntimeError(f"Pilot step failed; inspect {log}")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
    try:
        pins = read_json(args.initial_pilot / "sources/pins.json")["model"]
        for multiplier in policy["multipliers_in_order"]:
            root = args.output / f"dose-{multiplier}x"
            root.mkdir()
            design = scaled_design(base, units, multiplier,
                                   policy["manipulation"][str(multiplier)])
            design_path = root / "design"
            write_jsonl(design_path / "units.jsonl", (asdict(unit) for unit in units))
            atomic_json(design_path / "manifest.json", design_manifest(design, units))
            link_input(args.initial_pilot / "sources", root / "sources")
            link_input(args.initial_pilot / "instrument-v2/evaluations/original",
                       root / "evaluations/original")
            atomic_json(root / "pilot-run.json", {
                "status": "dose_pilot", "source_snapshot": snapshot,
                "design_sha256": file_digest(design_path / "manifest.json"),
                "dose_policy_sha256": file_digest(args.policy), "multiplier": multiplier,
            })
            state.update(status="preparing_candidate", multiplier=multiplier)
            save()
            prepared = []
            for run in policy["assignment_runs"]:
                step(python + ["exposurelab", "render", "--design", str(design_path),
                               "--run", str(run)], root / "logs" / f"render-{run:02d}.log")
                folder = root / "prepared" / f"run-{run:02d}"
                step(python + ["exposurelab.prepare", "--design", str(design_path),
                               "--run", str(run), "--model", pins["repository"],
                               "--revision", pins["revision"], "--replay",
                               str(root / "sources/replay.jsonl"), "--replay-provenance",
                               str(root / "sources/replay-provenance.json"), "--output", str(folder)],
                     root / "logs" / f"prepare-{run:02d}.log")
                prepared.append(folder)
            aligned = root / "aligned"
            step(python + ["exposurelab.alignment", "--prepared", *map(str, prepared),
                           "--output", str(aligned)], root / "logs/align.log")
            alignment = read_json(aligned / "alignment.json")
            for run, seed in zip(policy["assignment_runs"], policy["training_seeds"], strict=True):
                name = f"run-{run:02d}"
                training = root / "training" / name
                state.update(status="training_candidate", run=run)
                save()
                step(python + ["torch.distributed.run", "--standalone", "--nproc_per_node=8",
                               "-m", "exposurelab.train", "--prepared", str(aligned / name),
                               "--output", str(training), "--learning-rate", str(rate),
                               "--seed", str(seed), "--total-packs", str(alignment["total_packs"]),
                               "--max-hours", "1.5"], root / "logs" / f"train-{name}.log")
                final = training / "final-model"
                if read_json(final / "experiment-provenance.json")["status"] != "complete":
                    raise RuntimeError("A partial schedule cannot enter the assessment.")
                state["status"] = "evaluating_candidate"
                save()
                step(python + ["exposurelab.parallel_evaluate", "--model", str(final),
                               "--tasks", str(args.tasks), "--output",
                               str(root / "evaluations" / name), "--devices", "8"],
                     root / "logs" / f"evaluate-{name}.log")
                print(f"Completed {name} at {multiplier}x dose.", flush=True)
            result = assess(root, design_path, args.tasks, root / "evaluations", rate,
                            policy["assignment_runs"], selection)
            result["dose_multiplier"] = multiplier
            atomic_json(root / "assessment.json", result)
            state["assessments"].append(result)
            action = next_action(result)
            if action == "select":
                state.update(status="dose_candidate_passed", selected_root=str(root),
                             selected_multiplier=multiplier, selected_learning_rate=rate,
                             remaining=policy["remaining_after_selection"])
                save()
                return
            if action == "stop_for_instrument_failure":
                state["status"] = "dose_instrument_failure_requires_investigation"
                save()
                return
            save()
        state["status"] = "no_dose_passed_requires_new_pilot_policy"
        save()
    except BaseException as error:
        state.update(status="stopped_before_completion",
                     error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
