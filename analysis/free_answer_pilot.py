"""Prospective pilot qualification using strict held-out free-answer recall.

This is an opt-in endpoint. It never reclassifies historical four-way pilots.
"""

from analysis.adaptive_pilot import decision, instrument_checks
from analysis.crossed_intervals import crossed_interval, factorial_coefficients
from analysis.pilot_report import build_report, verify_predictions
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import file_digest, read_jsonl
from exposurelab.metrics import normalize_answer

ENDPOINT = "strict_heldout_free_answer_v1"


def free_answer_rows(predictions, tasks, units, design, run):
    """Recompute exact recall for one prespecified question per pilot unit."""
    by_unit = {unit.unit_id: unit for unit in units}
    selected = [task for task in tasks if task["task"] == "answer_free"]
    if (len(by_unit) != len(units) or len(selected) != len(units)
            or {task["unit_id"] for task in selected} != set(by_unit)
            or len({task["task_id"] for task in selected}) != len(selected)):
        raise ValueError("Require exactly one prespecified free-answer task per unit.")
    task_map = {task["task_id"]: task for task in selected}
    answers = [row for row in predictions if row["task"] == "answer_free"]
    if (len(answers) != len(selected)
            or {row["task_id"] for row in answers} != set(task_map)):
        raise ValueError("Missing or repeated free-answer predictions.")
    rows, seen = [], set()
    for prediction in answers:
        task = task_map[prediction["task_id"]]
        unit = by_unit[task["unit_id"]]
        if (task["options"] or task["correct"] is not None
                or task["reference"] != unit.objects[unit.answer]
                or task["unit_id"] in seen
                or any(prediction[key] != task[key] for key in
                       ("unit_id", "reference", "split", "template"))):
            raise ValueError("Free-answer task or prediction identity differs.")
        correct = normalize_answer(prediction["response"]) == normalize_answer(task["reference"])
        if type(prediction["correct"]) is not bool or prediction["correct"] != correct:
            raise ValueError("Stored correctness differs from exact answer matching.")
        rows.append({"run": run, "unit_id": unit.unit_id,
                     "stratum": (unit.relation, unit.base_cell),
                     "cell": assigned_cell(design, unit, run), "value": float(correct)})
        seen.add(unit.unit_id)
    return rows


def assess_free_answer(root, design_path, tasks_path, evaluations, rate, runs, policy):
    """Assess a new candidate under a policy pinned before its training."""
    if policy["qualification_endpoint"] != ENDPOINT:
        raise ValueError("This assessor requires an explicit free-answer qualification policy.")
    if file_digest(tasks_path) != policy["qualification_tasks_sha256"]:
        raise ValueError("Qualification tasks differ from the prospective policy.")
    selection = policy["qualification_selection"]
    report = build_report(root, design_path, tasks_path, evaluations)
    names = [f"run-{run:02d}" for run in runs]
    if any(name not in report["models"] for name in ["original", *names]):
        raise ValueError("Incomplete evaluations cannot qualify a candidate.")
    baseline = report["models"]["original"]
    checks = {"original": instrument_checks(baseline, baseline, selection)}
    design, units = load_design(design_path)
    if any(not unit.unit_id.startswith("pilot:") for unit in units):
        raise ValueError("This assessor is restricted to development pilot units.")
    tasks = list(read_jsonl(tasks_path))
    baseline_predictions = verify_predictions(evaluations / "original", tasks_path, baseline["identity"])
    baseline_rows = free_answer_rows(baseline_predictions, tasks, units, design, runs[0])
    observations = []
    for run, name in zip(runs, names, strict=True):
        model = report["models"][name]
        if model["exposure_integrity"]["learning_rate"] != rate:
            raise ValueError("Candidate learning rate differs from delivered exposure.")
        checks[name] = instrument_checks(model, baseline, selection)
        predictions = verify_predictions(evaluations / name, tasks_path, model["identity"])
        observations += free_answer_rows(predictions, tasks, units, design, run)
    interval = crossed_interval(observations, factorial_coefficients(
        design.entity_doses, design.fact_doses)["acquisition_high_vs_zero"])
    return {
        "qualification_endpoint": ENDPOINT,
        "learning_rate": rate, "assignment_runs": runs,
        "checks": checks, "acquisition": interval,
        **decision(interval, checks, selection),
        "original_correct": sum(row["value"] for row in baseline_rows),
        "original_units": len(baseline_rows),
        "tasks_sha256": file_digest(tasks_path),
        "input_evaluations_sha256": {
            name: file_digest(evaluations / name / "complete.json") for name in ["original", *names]},
        "interpretation": "Prospective development qualification, not a revision of earlier gates "
                          "or authorization for confirmatory interpretation.",
    }
