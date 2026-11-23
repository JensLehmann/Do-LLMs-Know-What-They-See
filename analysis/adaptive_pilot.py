"""Execute the recorded, finite learning-rate follow-up on pilot data only.

Invoke after inspecting the completed initial diagnostic report. This does not
reserve resources or launch confirmatory work. It reuses immutable exposure
schedules and resets each treatment to the original model.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys

from analysis.crossed_intervals import crossed_interval, factorial_coefficients
from analysis.pilot_report import build_report, verify_predictions
from analysis.pilot_uncertainty import measurement_rows
from exposurelab.__main__ import load_design
from exposurelab.io import atomic_json, file_digest, read_json
from exposurelab.pilot import remaining_seconds
from exposurelab.provenance import source_snapshot


def instrument_checks(model, baseline, policy):
    tasks = model["tasks"]
    return {
        **{f"{family}_valid": tasks[family]["valid_label_mean"] >= policy["strict_validity_minimum"]
           for family in policy["validity_families"]},
        "counting": tasks["frequency_control"]["correct_mean"] >= policy["counting_accuracy_minimum"],
        "instruction_retention": (
            baseline["tasks"]["instruction_control"]["correct_mean"]
            - tasks["instruction_control"]["correct_mean"]
        ) <= policy["instruction_accuracy_maximum_drop"],
    }


def decision(interval, checks, selection):
    if interval["runs"] != selection["required_seed_count"]:
        raise ValueError("A learning-rate decision requires all three independent seeds.")
    positive = interval["crossed_percentile_95"][0] > 0 and interval["run_level_t_95"][0] > 0
    acquired = interval["estimate"] >= selection["required_mean_gain"] and positive
    usable = all(all(values.values()) for values in checks.values())
    return {"acquisition_pass": acquired, "instrument_pass": usable,
            "candidate_pass": acquired and usable}


def assess(root, design_path, tasks, evaluations, rate, runs, policy):
    report = build_report(root, design_path, tasks, evaluations)
    names = [f"run-{run:02d}" for run in runs]
    if any(name not in report["models"] for name in ["original", *names]):
        raise ValueError("Incomplete candidate evaluations cannot be treated as a failed candidate.")
    baseline = report["models"]["original"]
    checks = {"original": instrument_checks(baseline, baseline, policy["selection"])}
    design, units = load_design(design_path)
    observations = []
    for run, name in zip(runs, names, strict=True):
        model = report["models"][name]
        if model["exposure_integrity"]["learning_rate"] != rate:
            raise ValueError("Candidate learning rate does not match its exposure record.")
        checks[name] = instrument_checks(model, baseline, policy["selection"])
        predictions = verify_predictions(evaluations / name, tasks, model["identity"])
        observations += measurement_rows(predictions, units, design, run)["accuracy"]
    interval = crossed_interval(observations, factorial_coefficients(
        design.entity_doses, design.fact_doses)["acquisition_high_vs_zero"])
    return {
        "learning_rate": rate, "assignment_runs": runs, "checks": checks, "acquisition": interval,
        **decision(interval, checks, policy["selection"]),
        "tasks_sha256": file_digest(tasks),
        "input_evaluations_sha256": {
            name: file_digest(evaluations / name / "complete.json") for name in ["original", *names]},
    }


def link_input(source, destination):
    source = source.resolve()
    if destination.is_symlink() or destination.exists():
        if destination.resolve() != source:
            raise ValueError(f"Existing input reference differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--instrument-results", type=Path, required=True)
    parser.add_argument("--instrument-tasks", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--diagnostic-report", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.initial_pilot, args.output = args.initial_pilot.resolve(), args.output.resolve()
    policy = read_json(args.policy)
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This runner cannot access confirmatory units.")
    initial = read_json(args.initial_pilot / "pilot-run.json")
    if source_snapshot() != initial["source_snapshot"]:
        raise SystemExit("The frozen scientific source changed.")
    for folder, expected_module in ((args.instrument_results, "analysis.instrument_queue"),
                                    (args.diagnostics, "analysis.diagnostics_queue")):
        state = read_json(folder / "queue.json")
        if state["status"] != "complete":
            raise SystemExit(f"Predecessor has not completed: {expected_module}")
        process = Path(f"/proc/{state['pid']}/cmdline")
        if process.exists() and process.read_bytes():
            raise SystemExit("A predecessor process is still active; do not overlap GPU jobs.")
    diagnostic_report = read_json(args.diagnostic_report)
    if diagnostic_report["status"] != "pilot_diagnostics" or diagnostic_report["pending_models"]:
        raise SystemExit("Review the complete initial likelihood/wording diagnostic first.")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    provenance = {
        "policy_sha256": file_digest(args.policy),
        "source_sha256": file_digest(Path(__file__)),
        "initial_diagnostic_report_sha256": file_digest(args.diagnostic_report),
        "deadline_utc": args.deadline_utc, "scientific_source_sha256": source_snapshot()["sha256"],
        "tasks_sha256": file_digest(args.instrument_tasks),
    }
    if (args.output / "provenance.json").exists():
        if read_json(args.output / "provenance.json") != provenance:
            raise SystemExit("Existing adaptive study has different provenance.")
    else:
        atomic_json(args.output / "provenance.json", provenance)
    state = {"status": "assessing_initial_rates", "pid": os.getpid(),
             "started_at": datetime.now(timezone.utc).isoformat(), "assessments": []}
    def save():
        atomic_json(args.output / "state.json", state)
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    python = [sys.executable, "-m"]
    def bounded(command, log):
        available = remaining_seconds(args.deadline_utc) - 600
        if available < 600:
            raise RuntimeError("Insufficient time in the existing allocation.")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as target:
            child = subprocess.Popen(command, stdout=target, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            try:
                code = child.wait(timeout=min(4500, available))
                if code:
                    raise RuntimeError(f"Pilot step failed ({code}); inspect {log}")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
    try:
        for rate, runs in ((5e-6, [0, 1, 2]), (1e-5, [3, 4, 5])):
            result = assess(args.initial_pilot, args.design, args.instrument_tasks,
                            args.instrument_results / "evaluations", rate, runs, policy)
            state["assessments"].append(result)
            save()
            if not all(result["checks"]["original"].values()):
                state["status"] = "original_instrument_requires_revision"
                save()
                return
            if result["candidate_pass"]:
                state.update(status="initial_candidate_passed", selected_learning_rate=rate,
                             remaining="Matched background check, readouts, power, and main protocol")
                save()
                return
        followup = policy["followup_if_both_initial_candidates_fail_acquisition"]
        # The recorded policy specifically covers failed acquisition. Other gate
        # failures need diagnosis rather than automatic increases in training strength.
        if any(item["acquisition_pass"] for item in state["assessments"]):
            state["status"] = "acquired_but_instrument_requires_revision"
            save()
            return
        for rate in followup["learning_rates_in_order"]:
            root = args.output / f"lr-{rate:.0e}"
            root.mkdir(parents=True, exist_ok=True)
            for name in ("aligned", "sources"):
                link_input(args.initial_pilot / name, root / name)
            link_input(args.instrument_tasks, root / "pilot-tasks.jsonl")
            link_input(args.instrument_results / "evaluations/original", root / "evaluations/original")
            manifest = {
                "status": "adaptive_pilot_running",
                "design_sha256": file_digest(args.design / "manifest.json"),
                "source_snapshot": source_snapshot(), "adaptive_provenance": provenance,
                "learning_rate": rate, "assignment_runs": followup["assignment_runs_for_each_candidate"],
            }
            manifest_path = root / "pilot-run.json"
            if manifest_path.exists() and read_json(manifest_path) != manifest:
                raise RuntimeError("Existing adaptive candidate manifest differs.")
            atomic_json(manifest_path, manifest)
            alignment = read_json(root / "aligned/alignment.json")
            state.update(status="running_candidate", current_learning_rate=rate)
            save()
            for run, seed in zip(followup["assignment_runs_for_each_candidate"],
                                 followup["training_seeds"], strict=True):
                name = f"run-{run:02d}"
                training = root / "training" / name
                final = training / "final-model"
                if not (final / "experiment-provenance.json").exists():
                    command = python + [
                        "torch.distributed.run", "--standalone", "--nproc_per_node=8",
                        "-m", "exposurelab.train", "--prepared", str(root / "aligned" / name),
                        "--output", str(training), "--learning-rate", str(rate),
                        "--seed", str(seed), "--total-packs", str(alignment["total_packs"]),
                        "--max-hours", "1",
                    ]
                    if (training / "latest.json").exists():
                        command += ["--resume", read_json(training / "latest.json")["checkpoint"]]
                    bounded(command, root / "logs" / f"train-{name}.log")
                folder = root / "evaluations" / name
                if not (folder / "complete.json").exists():
                    bounded(python + [
                        "exposurelab.parallel_evaluate", "--model", str(final),
                        "--tasks", str(args.instrument_tasks), "--output", str(folder), "--devices", "8",
                    ], root / "logs" / f"evaluate-{name}.log")
                print(f"Completed {name} at learning rate {rate}.", flush=True)
            result = assess(root, args.design, args.instrument_tasks, root / "evaluations", rate,
                            followup["assignment_runs_for_each_candidate"], policy)
            atomic_json(root / "assessment.json", result)
            state["assessments"].append(result)
            save()
            if result["candidate_pass"]:
                state.update(status="adaptive_candidate_passed", selected_learning_rate=rate,
                             selected_root=str(root),
                             remaining="Run matched background control, likelihood/readout controls, "
                                       "power analysis, and freeze main protocol")
                save()
                return
        state["status"] = "no_candidate_passed_requires_new_pilot_policy"
        save()
    except BaseException:
        state["status"] = "stopped_before_completion"
        save()
        raise


if __name__ == "__main__":
    main()
