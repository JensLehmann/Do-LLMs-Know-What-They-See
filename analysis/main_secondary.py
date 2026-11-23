"""Unit-level secondary observations and descriptive summaries for the main study."""

from collections import defaultdict
import math
import statistics

from analysis.crossed_intervals import estimate_contrast, factorial_coefficients
from analysis.main_observations import verify_rows
from exposurelab.design import assigned_cell
from exposurelab.metrics import auc, risk_coverage


def unit_observations(design, units, run, tasks, predictions):
    """Keep acquisition, prospective confidence, truth confidence and abstention separate."""
    predictions = verify_rows(tasks, predictions)
    by_id = {unit.unit_id: unit for unit in units}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in predictions:
        if row["unit_id"] not in by_id:
            if row["task"] not in {"instruction_control", "frequency_control"}:
                raise ValueError("Unexpected non-unit task in the main behavioral block.")
            continue
        grouped[row["unit_id"]][row["task"]].append(row)
    result = []
    for unit in units:
        observations = grouped[unit.unit_id]
        if (len(observations["exposure"]) != 6 or len(observations["truth"]) != 4
                or any(len(observations[key]) != 1 for key in (
                    "answer_choice", "answer_free", "prospective", "abstention"))):
            raise ValueError("Every bundle requires the full fixed behavioral instrument.")
        expected_truth = {f"{unit.unit_id}:truth:c{candidate}:t0" for candidate in range(4)}
        if {row["task_id"] for row in observations["truth"]} != expected_truth:
            raise ValueError("Truth confidence must cover all four candidates exactly once.")
        for family in ("exposure", "truth", "prospective", "answer_choice"):
            if any(row["expected_score"] is None or not math.isfinite(row["expected_score"])
                   or not 0 <= row["expected_score"] <= 1 for row in observations[family]):
                raise ValueError("Missing or invalid bounded secondary probability.")
        choice, free, prospective, abstention = (
            observations[key][0] for key in ("answer_choice", "answer_free", "prospective", "abstention"))
        truth = observations["truth"]
        if sum(row["reference"] == "true" for row in truth) != 1 or any(
                row["reference"] not in {"true", "false"} for row in truth):
            raise ValueError("Truth-confidence targets do not match the designated-candidate frame.")
        confidence = prospective["expected_score"]
        p_target = [row["expected_score"] for row in truth if row["reference"] == "true"][0]
        attempted = not abstention["abstained"]
        result.append({
            "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
            "base_cell": unit.base_cell, "run": run, "cell": assigned_cell(design, unit, run),
            "familiarity": statistics.mean(row["expected_score"] for row in observations["exposure"]),
            "familiarity_valid_fraction": statistics.mean(float(row["valid_label"])
                                                        for row in observations["exposure"]),
            "choice_correct": float(choice["correct"]), "choice_target_probability": choice["expected_score"],
            "free_correct": float(free["correct"]), "prospective_confidence": confidence,
            "prospective_brier": (confidence - float(free["correct"])) ** 2,
            "prospective_valid": float(prospective["valid_label"]),
            "prospective_option_mass": prospective["option_mass"],
            "truth_target_probability": p_target,
            "truth_decoy_probability": statistics.mean(
                row["expected_score"] for row in truth if row["reference"] == "false"),
            "truth_brier": statistics.mean(
                (row["expected_score"] - float(row["reference"] == "true")) ** 2 for row in truth),
            "truth_valid_fraction": statistics.mean(float(row["valid_label"]) for row in truth),
            "abstained": float(abstention["abstained"]), "attempted": float(attempted),
            "abstention_task_correct": float(abstention["correct"]),
            "incorrect_attempt": float(attempted and not abstention["correct"]),
        })
    return result


def summarize_group(rows):
    if not rows or len({row["unit_id"] for row in rows}) != len(rows):
        raise ValueError("A descriptive group must contain distinct unit bundles.")
    fields = (
        "familiarity", "familiarity_valid_fraction", "choice_correct", "choice_target_probability",
        "free_correct", "prospective_confidence", "prospective_brier", "prospective_valid",
        "prospective_option_mass", "truth_target_probability", "truth_decoy_probability",
        "truth_brier", "truth_valid_fraction", "abstained", "attempted", "abstention_task_correct",
        "incorrect_attempt",
    )
    means = {field: statistics.mean(row[field] for row in rows) for field in fields}
    attempts = sum(row["attempted"] for row in rows)
    outcomes = [int(row["free_correct"]) for row in rows]
    confidence = [row["prospective_confidence"] for row in rows]
    conditioned = {}
    for correct in (0, 1):
        selected = [row for row in rows if row["choice_correct"] == correct]
        conditioned[str(correct)] = {
            "units": len(selected),
            "mean_familiarity": statistics.mean(row["familiarity"] for row in selected) if selected else None,
        }
    return {
        "units": len(rows), "means": means,
        "confidence_minus_free_accuracy": means["prospective_confidence"] - means["free_correct"],
        "confidence_correctness_auc": auc(outcomes, confidence) if set(outcomes) == {0, 1} else None,
        "prospective_risk_coverage": risk_coverage([bool(value) for value in outcomes], confidence),
        "attempts": int(attempts),
        "risk_among_attempted": sum(row["incorrect_attempt"] for row in rows) / attempts if attempts else None,
        "familiarity_conditioned_on_choice_correctness": conditioned,
    }


def checkpoint_summary(rows):
    """Report explicit denominators and all planned scalar secondary contrasts."""
    rows = list(rows)
    if len({row["run"] for row in rows}) != 1:
        raise ValueError("Summarize one checkpoint/assignment view at a time.")
    groups = {"all_units": rows}
    for split in ("train", "validation", "test"):
        groups["split/" + split] = [row for row in rows if row["split"] == split]
    test = groups["split/test"]
    for relation in sorted({row["relation"] for row in test}):
        groups["test/relation/" + relation] = [row for row in test if row["relation"] == relation]
    for dose in (64, 256):
        groups[f"test/entity_dose/{dose}"] = [row for row in test if row["cell"][0] == dose]
    for entity in (64, 256):
        for fact in (0, 4, 16):
            groups[f"test/cell/{entity}/{fact}"] = [
                row for row in test if tuple(row["cell"]) == (entity, fact)]
    if any(not values for values in groups.values()):
        raise ValueError("The full split/relation/cell descriptive frame is required.")
    contrasts = {}
    for split in ("all_units", "split/test"):
        contrasts[split] = {}
        for metric in ("familiarity", "choice_correct", "free_correct", "truth_target_probability"):
            measured = [{**row, "value": row[metric]} for row in groups[split]]
            contrasts[split][metric] = {
                name: estimate_contrast(measured, coefficients)
                for name, coefficients in factorial_coefficients().items()
            }
    return {
        "status": "secondary_point_summaries_uncertainty_separate",
        "groups": {key: summarize_group(values) for key, values in groups.items()},
        "factorial_point_contrasts": contrasts,
        "interpretation": [
            "Repeated formulations are averaged within each unit before summary.",
            "Prospective confidence is evaluated against the separately generated free answer.",
            "Abstention outcomes come from a separate task and do not replace free-answer outcomes.",
            "Truth probabilities cover one designated true and three synthetic alternative assertions.",
            "Correctness-conditioned familiarity is descriptive because correctness is affected by exposure.",
            "No secondary p-values or changes to the six-test primary decision family are produced.",
        ],
    }


def original_adjusted_rows(trained, original, metric):
    """Subtract the same original bundle once, retaining the trained assignment."""
    by_id = {row["unit_id"]: row for row in original}
    if len(by_id) != len(original) or {row["unit_id"] for row in trained} != set(by_id):
        raise ValueError("Original and trained unit frames must match exactly.")
    if len(trained) != len(by_id):
        raise ValueError("Repeated trained unit.")
    result = []
    for row in trained:
        baseline = by_id[row["unit_id"]]
        if (row["split"], row["relation"], row["base_cell"]) != (
                baseline["split"], baseline["relation"], baseline["base_cell"]):
            raise ValueError("A bundle changed its identity or split between checkpoints.")
        result.append({**row, "value": row[metric] - baseline[metric]})
    return result
