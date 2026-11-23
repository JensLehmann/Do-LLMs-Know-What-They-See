"""Reference accuracy/calibration and paired missing-answer bounds."""
from analysis.natural_inference import summarize
from analysis.natural_models import block_weights
from analysis.secondary_quality_intervals import quality_point_metrics
from exposurelab.io import stable_seed


def quality_metrics(units, behavior, grades, *, weights=None):
    import numpy as np
    weights = np.ones(len(units)) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != (len(units),) or not np.isfinite(weights).all()
            or (weights < 0).any() or not behavior or set(behavior) != set(grades)):
        raise ValueError("Aligned nonnegative weights and matching stage panels required.")
    test = np.asarray([u["split"] == "test" for u in units])
    eligible = test & np.asarray([u["accuracy_eligible"] for u in units])
    metrics, coverage = {}, {}

    def mean(values, mask):
        mask = mask & (weights > 0)
        return float(np.average(values[mask], weights=weights[mask])) if mask.any() else None

    for stage, b in behavior.items():
        y = np.asarray(grades[stage], dtype=float)
        c = np.asarray(b["prospective"], dtype=float)
        attempted = np.asarray(b["attempted"], dtype=float)
        if (y.shape != weights.shape or c.shape != weights.shape
                or attempted.shape != weights.shape or not np.isfinite(c).all()
                or ((c < 0) | (c > 1)).any() or np.isinf(y).any() or np.isinf(attempted).any()
                or not np.isin(y[np.isfinite(y)], [0, 1]).all()
                or not np.isin(attempted[np.isfinite(attempted)], [0, 1]).all()):
            raise ValueError("Invalid confidence, grade or attempt arrays.")
        scored = eligible & np.isfinite(y)
        prefix = stage + "/"
        metrics[prefix + "prospective_mean"] = mean(c, test)
        metrics[prefix + "reference_accuracy"] = mean(y, scored)
        metrics[prefix + "reference_brier"] = mean((c - y)**2, scored)
        known_attempt = eligible & np.isfinite(attempted)
        metrics[prefix + "attempt_coverage_valid_decisions"] = mean(attempted, known_attempt)
        actual_attempts = scored & np.isfinite(attempted) & (attempted == 1)
        metrics[prefix + "reference_error_among_attempted"] = mean(1 - y, actual_attempts)
        coverage[stage] = {
            "eligible_test_units": int(eligible.sum()), "reference_scored_units": int(scored.sum()),
            "unresolved_reference_units": int((eligible & ~np.isfinite(y)).sum()),
            "valid_attempt_decisions": int(known_attempt.sum()),
        }
        mask = scored & (weights > 0)
        if mask.any():
            # Selective risk/ECE do not depend on the attempt indicators.
            dummy = np.zeros(int(mask.sum()))
            values, _ = quality_point_metrics(c[mask], y[mask], dummy, dummy, weights=weights[mask])
            for name, value in values.items():
                if name not in {"attempt_coverage", "risk_among_attempted"}:
                    metrics[prefix + name] = value
        else:
            for name in ["ece_10_fixed_bins", "confidence_correctness_auc",
                         *[f"selective_risk_at_{i/10:.1f}_coverage" for i in range(1, 11)]]:
                metrics[prefix + name] = None
    if {"base", "rlvr"} <= set(behavior):
        a, b = np.asarray(grades["base"], dtype=float), np.asarray(grades["rlvr"], dtype=float)
        common = eligible & np.isfinite(a) & np.isfinite(b)
        metrics["rlvr_minus_base/prospective_mean"] = mean(
            np.asarray(behavior["rlvr"]["prospective"]) - np.asarray(behavior["base"]["prospective"]), test)
        metrics["rlvr_minus_base/reference_accuracy"] = mean(b - a, common)
        lower = np.where(np.isfinite(b), b, 0) - np.where(np.isfinite(a), a, 1)
        upper = np.where(np.isfinite(b), b, 1) - np.where(np.isfinite(a), a, 0)
        metrics["rlvr_minus_base/reference_accuracy_unresolved_lower"] = mean(lower, eligible)
        metrics["rlvr_minus_base/reference_accuracy_unresolved_upper"] = mean(upper, eligible)
        coverage["paired_primary"] = {
            "reference_scored_units": int(common.sum()), "eligible_units": int(eligible.sum())}
    return {"metrics": metrics, "coverage": coverage}


def quality_intervals(units, behavior, grades, *, draws=5000, seed=2026102817, progress=None):
    import numpy as np
    if draws < 2:
        raise ValueError("At least two paired draws are required.")
    point = quality_metrics(units, behavior, grades)
    values = {key: [] for key in point["metrics"]}
    for i in range(draws):
        weights = block_weights(units, np.random.default_rng(stable_seed(seed, "natural_quality", i)))
        row = quality_metrics(units, behavior, grades, weights=weights)
        if set(row["metrics"]) != set(values):
            raise ValueError("Metric vector changed during resampling.")
        for key, value in row["metrics"].items():
            values[key].append(value)
        if progress and (i + 1) % 100 == 0:
            progress({"completed_draws": i + 1, "draws": draws})
    return {
        "status": "complete_behavior_bootstrap_with_explicit_undefined_metrics",
        "point": point, "draws": draws, "seed": seed,
        "results": {key: summarize(value, values[key]) for key, value in point["metrics"].items()},
        "interpretation": "Reference agreement and calibration conditional on frozen grading; unresolved-answer bounds are separate, and no nonmatch certifies real-world falsehood.",
    }
