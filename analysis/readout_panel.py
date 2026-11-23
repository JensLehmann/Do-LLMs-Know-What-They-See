"""Fit and summarize the initial pilot's CPU readout panel after diagnostics."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from analysis.auc_intervals import paired_auc_interval
from analysis.pilot_report import verify_exposure
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl
from exposurelab.pilot import remaining_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This panel is restricted to the initial pilot.")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {
        "status": "waiting_for_diagnostics", "pid": os.getpid(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_sha256": file_digest(Path(__file__)),
        "worker_sha256": file_digest(Path(__file__).with_name("readout_diagnostic.py")),
        "auc_source_sha256": file_digest(Path(__file__).with_name("auc_intervals.py")),
        "tasks_sha256": file_digest(args.tasks),
    }
    state_path = args.output / "state.json"
    if state_path.exists():
        previous = read_json(state_path)
        if any(previous[k] != state[k] for k in (
                "source_sha256", "worker_sha256", "auc_source_sha256", "tasks_sha256")):
            raise SystemExit("An existing readout panel has different source provenance.")
    atomic_json(state_path, state)
    try:
        while True:
            if remaining_seconds(args.deadline_utc) < 1200:
                raise RuntimeError("Too little allocation time remains.")
            diagnostics = read_json(args.diagnostics / "queue.json")
            if diagnostics["status"] == "complete":
                break  # CPU-only work can safely start once all required artifacts exist.
            process = Path(f"/proc/{diagnostics['pid']}/cmdline")
            if not process.exists() or not process.read_bytes():
                raise RuntimeError("Diagnostic worker queue stopped before completion.")
            time.sleep(30)
        state["status"] = "fitting_readouts"
        atomic_json(state_path, state)
        groups, reports, input_hashes = defaultdict(list), {}, {}
        for run in range(6):
            name = f"run-{run:02d}"
            folder = args.output / name
            identity, exposure = verify_exposure(args.pilot, name)
            if not (folder / "complete.json").exists():
                command = [
                    sys.executable, "-m", "analysis.readout_diagnostic",
                    "--design", str(args.design), "--run", str(run),
                    "--diagnostics", str(args.diagnostics / name),
                    "--original-diagnostics", str(args.diagnostics / "original"),
                    "--evaluations", str(args.evaluations / name), "--tasks", str(args.tasks),
                    "--output", str(folder),
                ]
                env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1"}
                with (args.output / f"{name}.log").open("a") as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=min(
                                       3600, remaining_seconds(args.deadline_utc) - 600))
            complete = read_json(folder / "complete.json")
            report = read_json(folder / "report.json")
            if (complete["status"] != "complete" or report["model"] != identity or
                    complete["report_sha256"] != file_digest(folder / "report.json") or
                    complete["test_scores_sha256"] != file_digest(folder / "test-scores.jsonl")):
                raise RuntimeError("Readout completion provenance differs.")
            reports[name] = report
            input_hashes[name] = file_digest(folder / "complete.json")
            groups[exposure["learning_rate"]].extend(read_jsonl(folder / "test-scores.jsonl"))
            state["last_completed_run"] = run
            atomic_json(state_path, state)
        universe = {u.unit_id: (u.relation, u.base_cell) for u in units if u.split == "test"}
        intervals = {}
        for rate, rows in groups.items():
            runs = sorted({row["run"] for row in rows})
            expected = {
                run: {u.unit_id: (int(assigned_cell(design, u, run)[1] == design.fact_doses[-1]),
                                  assigned_cell(design, u, run)[0])
                      for u in units if u.split == "test" and assigned_cell(design, u, run)[1] != 0}
                for run in runs
            }
            intervals[str(rate)] = {
                f"probe_minus_{baseline}_M{entity if entity is not None else 'pooled'}":
                    paired_auc_interval(rows, expected, universe, "assertion_probe", baseline,
                                        entity_dose=entity)
                for baseline in ("calibrated_verbal", "likelihood", "verbal_plus_likelihood")
                for entity in (None, *design.entity_doses)
            }
        atomic_json(args.output / "summary.json", {
            "status": "pilot_readout_diagnostics", "models": reports,
            "paired_auc_gaps_by_learning_rate": intervals, "input_complete_sha256": input_hashes,
            "confirmation_authorized": False,
            "interpretation": "Readout feasibility and controls only. Acquisition, instrument "
                              "validation, power, and protocol freeze are separate required gates.",
        })
        state.update(status="complete", summary_sha256=file_digest(args.output / "summary.json"))
        atomic_json(state_path, state)
    except BaseException:
        state["status"] = "stopped_before_completion"
        atomic_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
