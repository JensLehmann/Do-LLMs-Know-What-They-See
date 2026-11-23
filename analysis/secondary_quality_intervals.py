"""Crossed uncertainty for calibration, selective risk and abstention outcomes."""
from collections import defaultdict
import math
import random

from analysis.main_inference import analysis_seed, summarize_bootstrap
from exposurelab.design import assigned_cell

COVERAGES = tuple(index / 10 for index in range(1, 11))
FIELDS = ("prospective_confidence", "free_correct", "attempted", "incorrect_attempt")


def _compile(confidence, correct, attempted, incorrect_attempt):
    import numpy as np

    confidence, correct, attempted, incorrect_attempt = [
        np.asarray(value, dtype=float) for value in (confidence, correct, attempted, incorrect_attempt)]
    if (confidence.ndim != 1 or len(confidence) == 0
            or any(value.shape != confidence.shape for value in (correct, attempted, incorrect_attempt))
            or any(not np.isfinite(value).all() for value in (confidence, correct, attempted, incorrect_attempt))
            or np.any((confidence < 0) | (confidence > 1))
            or any(not np.isin(value, [0., 1.]).all() for value in (correct, attempted, incorrect_attempt))
            or np.any(incorrect_attempt > attempted)):
        raise ValueError("Complete bounded confidence and binary outcome arrays are required.")
    unique, groups = np.unique(confidence, return_inverse=True)
    return {"confidence": confidence, "correct": correct, "attempted": attempted,
            "incorrect_attempt": incorrect_attempt, "groups": groups, "group_count": len(unique),
            "bins": np.minimum((confidence * 10).astype(int), 9)}


def _metrics(data, weights, include_bins=False):
    import numpy as np

    weights = np.asarray(weights, dtype=float)
    if (weights.shape != data["confidence"].shape or not np.isfinite(weights).all()
            or np.any(weights < 0) or weights.sum() <= 0):
        raise ValueError("A nonempty finite nonnegative unit-weight frame is required.")
    total = float(weights.sum())
    y, c = data["correct"], data["confidence"]
    bin_weight = np.bincount(data["bins"], weights=weights, minlength=10)
    bin_confidence = np.bincount(data["bins"], weights=weights * c, minlength=10)
    bin_correct = np.bincount(data["bins"], weights=weights * y, minlength=10)
    ece = float(np.abs(bin_confidence - bin_correct).sum() / total)
    positive = np.bincount(data["groups"], weights=weights * y, minlength=data["group_count"])
    negative = np.bincount(data["groups"], weights=weights * (1 - y), minlength=data["group_count"])
    positives, negatives = float(positive.sum()), float(negative.sum())
    auc = None
    if positives > 0 and negatives > 0:
        below = np.cumsum(negative) - negative
        auc = float(np.sum(positive * (below + .5 * negative)) / (positives * negatives))
    attempt_weight = float(np.sum(weights * data["attempted"]))
    attempt_errors = float(np.sum(weights * data["incorrect_attempt"]))
    values = {
        "ece_10_fixed_bins": ece, "confidence_correctness_auc": auc,
        "attempt_coverage": attempt_weight / total,
        "risk_among_attempted": attempt_errors / attempt_weight if attempt_weight else None,
    }
    # Confidence ties receive uniform fractional mass. This is expected risk
    # under random tie resolution, not an arbitrary ordering of tied unit IDs.
    group_weight = (positive + negative)[::-1]
    group_errors = negative[::-1]
    cumulative_weight = np.cumsum(group_weight)
    cumulative_errors = np.cumsum(group_errors)
    for coverage in COVERAGES:
        target = coverage * total
        index = min(int(np.searchsorted(cumulative_weight, target, side="left")), len(group_weight) - 1)
        before_weight = float(cumulative_weight[index - 1]) if index else 0.
        before_errors = float(cumulative_errors[index - 1]) if index else 0.
        if group_weight[index] <= 0:
            raise ValueError("A positive target coverage has no selected confidence mass.")
        fraction = (target - before_weight) / group_weight[index]
        values[f"selective_risk_at_{coverage:.1f}_coverage"] = float(
            (before_errors + fraction * group_errors[index]) / target)
    bins = [{
        "lower": index / 10, "upper": (index + 1) / 10,
        "weight": float(bin_weight[index]),
        "mean_confidence": float(bin_confidence[index] / bin_weight[index]) if bin_weight[index] else None,
        "accuracy": float(bin_correct[index] / bin_weight[index]) if bin_weight[index] else None,
    } for index in range(10)] if include_bins else None
    return values, bins


def quality_point_metrics(confidence, correct, attempted, incorrect_attempt, weights=None):
    import numpy as np

    data = _compile(confidence, correct, attempted, incorrect_attempt)
    return _metrics(data, np.ones(len(data["confidence"])) if weights is None else weights, include_bins=True)


def prepare_quality_panel(design, units, rows_by_run, *, baseline=None, baseline_kind=None):
    import numpy as np

    units = tuple(units)
    design.validate()
    if (len(units) != design.units or len({unit.unit_id for unit in units}) != len(units)
            or set(rows_by_run) != set(range(6)) or any(type(run) is not int for run in rows_by_run)
            or (baseline is None) != (baseline_kind is None)
            or baseline_kind not in {None, "original", "matched-control"}):
        raise ValueError("Require the full six-treatment frame and an explicitly identified shared baseline.")

    def align(rows, run):
        indexed = {row["unit_id"]: row for row in rows}
        if len(indexed) != len(rows) or set(indexed) != {unit.unit_id for unit in units}:
            raise ValueError("The entire unique unit frame must be retained.")
        aligned = []
        for unit in units:
            row = indexed[unit.unit_id]
            if (row["split"], row["relation"], row["base_cell"]) != (
                    unit.split, unit.relation, unit.base_cell):
                raise ValueError("A quality observation changed its unit or stratum.")
            if run is not None and (type(row["run"]) is not int or row["run"] != run
                                    or tuple(row["cell"]) != assigned_cell(design, unit, run)):
                raise ValueError("A quality observation changed its assignment.")
            aligned.append(row)
        arrays = {field: np.asarray([row[field] for row in aligned], dtype=float) for field in FIELDS}
        _compile(*(arrays[field] for field in FIELDS))
        return arrays

    return {"design": design, "units": units,
            "runs": {run: align(rows, run) for run, rows in rows_by_run.items()},
            "baseline": align(baseline, None) if baseline is not None else None,
            "baseline_kind": baseline_kind}


def quality_interval_vector(panel, *, split="test", relation=None, entity_dose=None,
                            fact_dose=None, draws=5000, seed=None):
    """All fixed draws per metric; an undefined point/draw withholds that metric's CI."""
    import numpy as np

    if (split not in {"test", "all"} or type(draws) is not int or draws < 100
            or entity_dose not in {None, 64, 256} or fact_dose not in {None, 0, 4, 16}):
        raise ValueError("Invalid fixed quality-analysis scope or draw count.")
    units, design = panel["units"], panel["design"]
    if relation is not None and relation not in {unit.relation for unit in units}:
        raise ValueError("Unknown quality-analysis relation.")
    universe = [index for index, unit in enumerate(units)
                if (split == "all" or unit.split == split) and (relation is None or unit.relation == relation)]
    strata = defaultdict(list)
    for index in sorted(universe, key=lambda index: units[index].unit_id):
        unit = units[index]
        strata[unit.split, unit.relation, unit.base_cell].append(index)
    selected, original = {}, {}
    for run in range(6):
        indices = np.asarray([
            index for index in universe
            if (entity_dose is None or assigned_cell(design, units[index], run)[0] == entity_dose)
            and (fact_dose is None or assigned_cell(design, units[index], run)[1] == fact_dose)], dtype=int)
        if not len(indices):
            raise ValueError("The quality subgroup is empty in a required run.")
        data = _compile(*(panel["runs"][run][field][indices] for field in FIELDS))
        selected[run] = (indices, data)
        if panel["baseline"] is not None:
            original[run] = _compile(*(panel["baseline"][field][indices] for field in FIELDS))

    def estimate(weights, include_bins=False):
        values, bins = {}, {}
        for run, (indices, data) in selected.items():
            raw, table = _metrics(data, weights[indices], include_bins=include_bins)
            if original:
                baseline_values, baseline_table = _metrics(original[run], weights[indices], include_bins=include_bins)
                raw = {name: value - baseline_values[name]
                       if value is not None and baseline_values[name] is not None else None
                       for name, value in raw.items()}
            values[run] = raw
            if include_bins:
                bins[run] = {"treatment": table, "baseline": baseline_table if original else None}
        return values, bins

    name = "/".join([
        "secondary_quality", panel["baseline_kind"] + "_adjusted" if panel["baseline_kind"] else "raw",
        split, relation or "all_relations", str(entity_dose) if entity_dose else "both_entity_doses",
        str(fact_dose) if fact_dose is not None else "all_fact_doses"])
    seed = analysis_seed(name) if seed is None else seed
    points, bins = estimate(np.ones(len(units)), include_bins=True)
    metric_names = list(points[0])
    samples = {metric: [] for metric in metric_names}
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    for _ in range(draws):
        sampled = [index for _, members in sorted(strata.items())
                   for index in unit_rng.choices(members, k=len(members))]
        weights = np.bincount(sampled, minlength=len(units))
        values, _ = estimate(weights)
        runs = run_rng.choices(range(6), k=6)
        for metric in metric_names:
            samples[metric].append(
                math.fsum(values[run][metric] for run in runs) / 6
                if all(values[run][metric] is not None for run in range(6)) else None)
    results = {}
    for metric, values in samples.items():
        per_run = {run: points[run][metric] for run in range(6)}
        undefined = [index for index, value in enumerate(values) if value is None]
        if undefined or any(value is None for value in per_run.values()):
            results[metric] = {
                "status": "incomplete_quality_uncertainty_undefined_estimand",
                "component": name + "/" + metric, "run_estimates": per_run,
                "estimate": math.fsum(per_run.values()) / 6
                if all(value is not None for value in per_run.values()) else None,
                "bootstrap_estimates": values, "undefined_draw_indices": undefined,
                "draws": draws, "seed": seed, "runs": 6, "discarded_draws": 0, "interval": None,
                "reason": "A required run has one correctness class or no attempted answers; no imputation or subset CI.",
            }
        else:
            results[metric] = summarize_bootstrap(
                name + "/" + metric, per_run, values, draws=draws, unit_count=len(universe), seed=seed)
    return {
        "status": "all_quality_draws_evaluated_undefined_intervals_explicit",
        "analysis": name, "results": results, "point_reliability_tables_by_run": bins,
        "draws": draws, "seed": seed, "runs": 6, "unit_universe": len(universe),
        "subgroup_units_by_run": {run: len(item[0]) for run, item in selected.items()},
        "baseline_kind": panel["baseline_kind"],
        "shared_baseline_checkpoints": 1 if original else 0,
        "definitions": {
            "calibration": "Ten fixed equal-width confidence bins; empty bins have zero mass.",
            "selective_risk": "Expected free-answer error at coverage0.1 through1.0; confidence ties use uniform fractional mass.",
            "abstention": "Risk uses the separate abstention task; confidence calibration targets the free answer.",
            "undefined": "Keep all draw slots and all six runs; no CI if any required estimand is undefined.",
        },
        "limitations": [
            "Normalized report scores do not by themselves demonstrate reporting competence.",
            "The documented limits of the frozen six-run approximation still apply.",
            "These secondary metrics do not add primary decision tests.",
        ],
    }
