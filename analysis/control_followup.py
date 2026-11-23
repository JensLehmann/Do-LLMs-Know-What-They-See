"""Run the prepared background control only after the adaptive pilot selects a rate."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from analysis.adaptive_pilot import instrument_checks, link_input
from analysis.pilot_report import build_report
from exposurelab.io import atomic_json, file_digest, read_json
from exposurelab.pilot import remaining_seconds
from exposurelab.provenance import source_snapshot

PASSED = {"adaptive_candidate_passed", "initial_candidate_passed"}
STOPPED = {"no_candidate_passed_requires_new_pilot_policy",
           "original_instrument_requires_revision",
           "acquired_but_instrument_requires_revision", "stopped_before_completion"}


def selected_rate(state):
    if state["status"] not in PASSED:
        return None
    rate = state["selected_learning_rate"]
    matching = [row for row in state["assessments"] if row["learning_rate"] == rate]
    if (len(matching) != 1 or not matching[0]["candidate_pass"]
            or not matching[0]["acquisition_pass"] or not matching[0]["instrument_pass"]):
        raise ValueError("Selected rate lacks passing acquisition and instrument evidence.")
    return rate


def adaptive_process_live(pid):
    path = Path(f"/proc/{pid}/cmdline")
    try:
        return b"analysis.adaptive_pilot" in path.read_bytes()
    except FileNotFoundError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--initial-pilot", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--selection-policy", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    args.control = args.control.resolve()
    lock = (args.control / ".followup.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    initial = read_json(args.initial_pilot / "pilot-run.json")
    if source_snapshot() != initial["source_snapshot"]:
        raise SystemExit("Frozen scientific source changed.")
    predecessor = read_json(args.adaptive / "provenance.json")
    if (predecessor["policy_sha256"] != file_digest(args.selection_policy)
            or predecessor["tasks_sha256"] != file_digest(args.tasks)):
        raise SystemExit("Selection policy or measurement instrument differs from the predecessor.")
    inspection = read_json(args.control / "text-inspection.json")
    if (inspection["status"] != "passed_agent_segmentation_spot_check_not_trained"
            or inspection["segmentation_failures_identified"]
            or file_digest(args.control / "text-inspection-sample.json") != inspection["sample_sha256"]):
        raise SystemExit("Control text inspection is absent, failed or inconsistent.")
    provenance = {
        "processor_sha256": file_digest(Path(__file__)),
        "prepared_control_sha256": file_digest(args.control / "control.json"),
        "inspection_sha256": file_digest(args.control / "text-inspection.json"),
        "selection_policy_sha256": file_digest(args.selection_policy),
        "tasks_sha256": file_digest(args.tasks), "deadline_utc": args.deadline_utc,
        "adaptive_provenance_sha256": file_digest(args.adaptive / "provenance.json"),
    }
    prov_path = args.control / "followup-provenance.json"
    if prov_path.exists() and read_json(prov_path) != provenance:
        raise SystemExit("Existing control follow-up has different provenance.")
    atomic_json(prov_path, provenance)
    state_path = args.control / "followup-state.json"
    state = {"status": "waiting_for_adaptive_selection", "pid": os.getpid(),
             "started_at": datetime.now(timezone.utc).isoformat()}
    def save():
        atomic_json(state_path, state)
    def stop_signal(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    save()
    def bounded(command, log_name):
        available = remaining_seconds(args.deadline_utc) - 600
        if available < 600:
            raise RuntimeError("Insufficient time in the existing allocation.")
        log = args.control / "logs" / log_name
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as output:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            try:
                if child.wait(timeout=min(4500, available)):
                    raise RuntimeError(f"Control step failed; inspect {log}")
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
    try:
        while True:
            adaptive = read_json(args.adaptive / "state.json")
            live = adaptive_process_live(adaptive["pid"])
            if adaptive["status"] in STOPPED and not live:
                state.update(status="no_control_run_without_selected_treatment",
                             predecessor_status=adaptive["status"])
                save()
                return
            if adaptive["status"] in PASSED and not live:
                rate = selected_rate(adaptive)
                break
            if not live:
                raise RuntimeError("Adaptive predecessor exited without a valid terminal selection.")
            if remaining_seconds(args.deadline_utc) < 1800:
                raise RuntimeError("Allocation deadline reached while awaiting selection.")
            time.sleep(10)
        running = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True).stdout.strip()
        if running:
            raise RuntimeError("GPU processes remain active; do not overlap control training.")
        state.update(status="training_control", learning_rate=rate,
                     selected_adaptive_state_sha256=file_digest(args.adaptive / "state.json"))
        save()
        training = args.control / "training/background"
        final = training / "final-model"
        alignment = read_json(args.control / "aligned/alignment.json")
        python = [sys.executable, "-m"]
        if not (final / "experiment-provenance.json").exists():
            command = python + [
                "torch.distributed.run", "--standalone", "--nproc_per_node=8",
                "-m", "exposurelab.train", "--prepared", str(args.control / "aligned/run-00"),
                "--output", str(training), "--learning-rate", str(rate), "--seed", "202610259",
                "--total-packs", str(alignment["total_packs"]), "--max-hours", "1",
            ]
            if (training / "latest.json").exists():
                command += ["--resume", read_json(training / "latest.json")["checkpoint"]]
            bounded(command, "train-background.log")
        state["status"] = "evaluating_control"
        save()
        evaluations = args.control / "evaluations"
        link_input(args.initial_pilot / "instrument-v2/evaluations/original", evaluations / "original")
        if not (evaluations / "background/complete.json").exists():
            bounded(python + ["exposurelab.parallel_evaluate", "--model", str(final),
                             "--tasks", str(args.tasks), "--output", str(evaluations / "background"),
                             "--devices", "8"], "evaluate-background.log")
        report = build_report(args.control, args.design, args.tasks, evaluations)
        policy = read_json(args.selection_policy)["selection"]
        checks = instrument_checks(report["models"]["background"], report["models"]["original"], policy)
        if report["models"]["background"]["exposure_integrity"]["learning_rate"] != rate:
            raise ValueError("Control and selected treatment rates differ.")
        atomic_json(args.control / "background-report.json", report)
        state.update(status="control_checks_passed" if all(checks.values())
                     else "control_retention_requires_investigation",
                     checks=checks, report_sha256=file_digest(args.control / "background-report.json"),
                     remaining="Selected-treatment behavioral/readout controls, power and main protocol.")
        save()
    except BaseException:
        state["status"] = "stopped_before_completion"
        save()
        raise


if __name__ == "__main__":
    main()
