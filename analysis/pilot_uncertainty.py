"""Pilot-only crossed run/unit intervals, separated by learning-rate candidate."""

import argparse
from collections import defaultdict
from pathlib import Path
import statistics

from analysis.crossed_intervals import crossed_interval, factorial_coefficients
from analysis.pilot_report import verify_exposure, verify_predictions
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, file_digest, read_json


def measurement_rows(predictions, units, design, run):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        if row["task"] == "exposure":
            grouped[row["unit_id"]]["familiarity"].append(row["expected_score"])
        elif row["task"] == "answer_choice":
            grouped[row["unit_id"]]["accuracy"].append(float(row["correct"]))
    rows = {"accuracy": [], "familiarity": []}
    for unit in units:
        values = grouped[unit.unit_id]
        if len(values["accuracy"]) != 1 or len(values["familiarity"]) != 6:
            raise ValueError("Expected one answer and six repeated familiarity measurements per unit.")
        for metric in rows:
            if any(v is None for v in values[metric]):
                raise ValueError("Missing measurement; do not drop it silently.")
            rows[metric].append({
                "run": run, "unit_id": unit.unit_id,
                "stratum": (unit.relation, unit.base_cell),
                "cell": assigned_cell(design, unit, run),
                "value": statistics.mean(values[metric]),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--evaluations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh analysis output path.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This analysis is restricted to the pilot.")
    pilot = read_json(args.pilot / "pilot-run.json")
    if pilot["design_sha256"] != file_digest(args.design / "manifest.json"):
        raise SystemExit("Pilot assignment provenance differs.")
    tasks = args.tasks or args.pilot / "pilot-tasks.jsonl"
    evaluations = args.evaluations or args.pilot / "evaluations"
    groups = defaultdict(lambda: {"runs": [], "accuracy": [], "familiarity": []})
    inputs, pending = {}, []
    for run in range(6):
        name = f"run-{run:02d}"
        folder = evaluations / name
        if not (folder / "complete.json").exists():
            pending.append(name)
            continue
        identity, exposure = verify_exposure(args.pilot, name)
        predictions = verify_predictions(folder, tasks, identity)
        measured = measurement_rows(predictions, units, design, run)
        group = groups[str(exposure["learning_rate"])]
        group["runs"].append(run)
        for metric, values in measured.items():
            group[metric].extend(values)
        inputs[name] = file_digest(folder / "complete.json")
    coefficients = factorial_coefficients(design.entity_doses, design.fact_doses)
    reports = {}
    for rate, group in sorted(groups.items()):
        if len(group["runs"]) < 2:
            reports[rate] = {"status": "insufficient_independent_runs", "runs": group["runs"]}
            continue
        acquisition = crossed_interval(group["accuracy"], coefficients["acquisition_high_vs_zero"],
                                       draws=args.draws)
        complete = len(group["runs"]) == 3
        clear_positive = acquisition["crossed_percentile_95"][0] > 0 and \
            acquisition["run_level_t_95"][0] > 0
        familiarity = {name: crossed_interval(group["familiarity"], coefficients[name],
                                             draws=args.draws)
                       for name in ("entity", "fact", "interaction")}
        reports[rate] = {
            "status": "all_three_pilot_seeds" if complete else "partial_seed_group",
            "acquisition": acquisition,
            "acquisition_gate_pass": complete and acquisition["estimate"] >= .15 and clear_positive,
            "familiarity_exploratory_only": familiarity,
            "interpretation": "Do not interpret exposure-report contrasts as metamemory evidence "
                              "unless acquisition and instrument checks pass.",
        }
    source_files = ("pilot_uncertainty.py", "crossed_intervals.py", "pilot_report.py")
    atomic_json(args.output, {
        "status": "pilot_diagnostics_only", "confirmation_authorized": False,
        "groups_by_learning_rate": reports, "pending_evaluations": pending,
        "input_completion_sha256": inputs, "tasks_sha256": file_digest(tasks),
        "analysis_sources_sha256": {name: file_digest(Path(__file__).with_name(name))
                                    for name in source_files},
        "still_required": ["Full revised-instrument validation", "Probe and comparison controls",
                           "Power/precision simulation including the pair comparison graph",
                           "Main protocol and multiplicity rule frozen before confirmation"],
    })
    for rate, result in reports.items():
        if "acquisition" in result:
            print(rate, "high-minus-zero accuracy:", result["acquisition"]["estimate"],
                  "95% crossed interval:", result["acquisition"]["crossed_percentile_95"])


if __name__ == "__main__":
    main()
