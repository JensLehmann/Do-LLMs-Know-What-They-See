"""Collapse repeated pilot comparisons before any population-level inference."""

import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics

from analysis.pilot_report import verify_exposure, verify_predictions
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl


def probability_checks(task, row):
    probabilities = row["option_probabilities"]
    if set(probabilities) != set(task["options"]):
        raise ValueError("Incomplete option probabilities.")
    if (any(not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities.values())
            or abs(sum(probabilities.values()) - 1) > 1e-6):
        raise ValueError("Invalid normalized probabilities.")
    if row["valid_label"] != (row["response"] in task["options"]):
        raise ValueError("Strict response-validity metadata differs.")
    mass = row["option_mass"]
    if not isinstance(mass, (float, int)) or not math.isfinite(mass) or not 0 <= mass <= 1 + 1e-6:
        raise ValueError("Missing or invalid permitted-label mass.")
    return probabilities


def pair_edges(tasks, predictions, design, units, run):
    by_unit = {u.unit_id: u for u in units}
    task_map = {t["task_id"]: t for t in tasks if t["task"] == "pairwise"}
    rows = [r for r in predictions if r["task"] == "pairwise"]
    if (len(rows) != len(task_map)
            or {r["task_id"] for r in rows} != set(task_map)):
        raise ValueError("Missing or repeated pairwise predictions.")
    grouped = defaultdict(list)
    for row in rows:
        task = task_map[row["task_id"]]
        left, right = (by_unit[task[key]] for key in ("unit_id", "other_unit_id"))
        if left.relation != right.relation or left.split != right.split or left == right:
            raise ValueError("Invalid matched comparison edge.")
        for key in ("other_unit_id", "comparison", "entity_doses", "fact_doses", "run"):
            if row[key] != task[key]:
                raise ValueError("Comparison metadata changed during evaluation.")
        cells = [assigned_cell(design, unit, run) for unit in (left, right)]
        if (task["run"] != run or [cell[0] for cell in cells] != task["entity_doses"]
                or [cell[1] for cell in cells] != task["fact_doses"]):
            raise ValueError("Comparison dose labels differ from the assignment.")
        kind = task["comparison"]
        if kind in ("entity", "entity_tie"):
            dose = task["entity_doses"]
        elif kind in ("fact", "detection", "conflict"):
            dose = task["fact_doses"]
        else:
            raise ValueError("Unknown comparison family.")
        if dose[0] == dose[1]:
            raise ValueError("Preference direction is undefined.")
        preferred = "A" if dose[0] > dose[1] else "B"
        probs = probability_checks(task, row)
        tie = probs.get("C", 0.0)
        key = (kind, *sorted((left.unit_id, right.unit_id)))
        grouped[key].append({
            "orientation": (left.unit_id, task["template"]),
            "value": probs[preferred] + .5 * tie,
            "target_probability": probs[preferred], "tie_probability": tie,
            "valid": float(row["valid_label"]), "option_mass": row["option_mass"],
            "unconditional_generated_target_fraction": float(row["response"] == preferred),
        })
    result = []
    for (kind, first, second), repeats in sorted(grouped.items()):
        templates = (0,) if kind == "entity_tie" else (0, 1)
        expected = {(uid, template) for uid in (first, second) for template in templates}
        if (len(repeats) != len(expected)
                or {r["orientation"] for r in repeats} != expected):
            raise ValueError("Need all wordings and both presentation orders exactly once.")
        unit = by_unit[first]
        result.append({
            "comparison": kind, "unit_a": first, "unit_b": second,
            "run": run, "relation": unit.relation, "split": unit.split,
            "repeated_measurements": len(repeats),
            **{key: statistics.mean(r[key] for r in repeats) for key in (
                "value", "target_probability", "tie_probability", "valid", "option_mass",
                "unconditional_generated_target_fraction")},
        })
    return result


def alternative_units(tasks, predictions, original_reports, design, units, run):
    task_map = {t["task_id"]: t for t in tasks if t["task"] == "counterfactual_exposure"}
    alternatives = [r for r in predictions if r["task"] == "counterfactual_exposure"]
    if (len(alternatives) != len(task_map)
            or {r["task_id"] for r in alternatives} != set(task_map)):
        raise ValueError("Missing or repeated alternative-object reports.")
    designated = defaultdict(list)
    for row in original_reports:
        if row["task"] == "exposure":
            designated[row["unit_id"]].append(row)
    grouped = defaultdict(list)
    for row in alternatives:
        task = task_map[row["task_id"]]
        probability_checks(task, row)
        grouped[row["unit_id"]].append((task, row))
    result = []
    for unit in units:
        observed = grouped[unit.unit_id]
        expected = {(candidate, template, wording) for candidate in range(4)
                    if candidate != unit.answer for template in range(2) for wording in range(3)}
        if (len(observed) != 18 or
                {(t["candidate"], t["template"], t["wording"]) for t, _ in observed} != expected
                or any(t["designated_candidate"] != unit.answer for t, _ in observed)):
            raise ValueError("Need every alternative object and wording once per unit.")
        target = designated[unit.unit_id]
        expected_ids = {
            f"{unit.unit_id}:exposure:t{template}:w{wording}"
            for template in range(2) for wording in range(3)}
        if len(target) != 6 or {r["task_id"] for r in target} != expected_ids:
            raise ValueError("Need six matching designated-object reports.")
        all_rows = [r for _, r in observed] + target
        if any(not isinstance(r["expected_score"], (int, float))
               or not math.isfinite(r["expected_score"])
               or not 0 <= r["expected_score"] <= 1 for r in all_rows):
            raise ValueError("Missing or invalid familiarity score.")
        target_score = statistics.mean(r["expected_score"] for r in target)
        alternative_score = statistics.mean(r["expected_score"] for _, r in observed)
        result.append({
            "unit_id": unit.unit_id, "run": run, "relation": unit.relation, "split": unit.split,
            "stratum": [unit.relation, unit.base_cell],
            "cell": assigned_cell(design, unit, run),
            "designated_score": target_score, "alternative_score": alternative_score,
            "value": target_score - alternative_score,
            "strict_valid_fraction": statistics.mean(float(r["valid_label"]) for r in all_rows),
            "option_mass": statistics.mean(r["option_mass"] for r in all_rows),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--instrument-tasks", type=Path, required=True)
    parser.add_argument("--instrument-evaluations", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--assignment-run", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh behavioral report path.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This developing report is restricted to pilot units.")
    if args.model_name == "original":
        pins = read_json(args.pilot / "sources/pins.json")["model"]
        identity = {"model": pins["repository"], "revision": pins["revision"]}
        exposure = None
    else:
        if (args.model_name != "background"
                and args.model_name != f"run-{args.assignment_run:02d}"):
            raise ValueError("Trained model and assignment run differ.")
        identity, exposure = verify_exposure(args.pilot, args.model_name)
    predictions = verify_predictions(args.evaluations, args.tasks, identity)
    reports = verify_predictions(args.instrument_evaluations, args.instrument_tasks, identity)
    if predictions is None or reports is None:
        raise ValueError("Both evaluation panels must be complete.")
    tasks = list(read_jsonl(args.tasks))
    edges = pair_edges(tasks, predictions, design, units, args.assignment_run)
    unit_rows = alternative_units(tasks, predictions, reports, design, units, args.assignment_run)
    groups = defaultdict(list)
    for edge in edges:
        groups[edge["comparison"]].append(edge)
    atomic_json(args.output, {
        "status": "pilot_behavioral_diagnostics", "identity": identity,
        "exposure_integrity": exposure, "assignment_run": args.assignment_run,
        "tasks_sha256": file_digest(args.tasks),
        "instrument_tasks_sha256": file_digest(args.instrument_tasks),
        "evaluation_sha256": file_digest(args.evaluations / "complete.json"),
        "instrument_evaluation_sha256": file_digest(args.instrument_evaluations / "complete.json"),
        "analysis_source_sha256": file_digest(Path(__file__)),
        "edge_summaries": {
            kind: {"edges": len(rows), **{
                key: statistics.mean(row[key] for row in rows)
                for key in ("value", "target_probability", "tie_probability", "valid", "option_mass")}}
            for kind, rows in sorted(groups.items())},
        "edges": edges, "alternative_unit_rows": unit_rows,
        "interpretation": [
            "No intervals or confirmatory decisions are issued by this single-model report.",
            "Edges sharing a unit are dependent; resample endpoint units and training runs.",
            "Entity comparisons measure preference for higher entity exposure, not correctness.",
            "Other comparisons are oriented toward higher fact exposure.",
            "Tie-allowed value gives ties half weight; explicit tie probability is also reported.",
            "Invalid responses are retained and cannot be hidden by normalized probabilities.",
            "All alternatives and prompt wordings are collapsed within unit.",
        ],
    })
    print(f"Reported {len(edges)} comparison edges and {len(unit_rows)} entity bundles.")


if __name__ == "__main__":
    main()
