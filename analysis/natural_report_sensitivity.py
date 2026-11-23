"""Secondary generated-category scores, separate from expected-category scores."""
from collections import Counter, defaultdict
import math


def decoded_behavior(units, tasks, rows):
    """Keep invalid generated labels missing; never assign them a zero rating."""
    import numpy as np
    from analysis.natural_data import aligned_behavior
    result = aligned_behavior(units, tasks, rows)
    task_by_id = {t["task_id"]: t for t in tasks}

    def value(task_id):
        task, row = task_by_id[task_id], rows[task_id]
        if row["valid_label"] != (row["response"] in task["options"]):
            raise ValueError("Generated label validity differs.")
        return task["option_values"].get(row["response"], np.nan)

    exposure, truth, confidence = [], [], []
    for unit in units:
        uid = unit["unit_id"]
        exposure.append([[value(f"{uid}:exposure:w{w}:f{f}") for f in range(3)] for w in range(2)])
        truth.append([value(f"{uid}:truth:w{w}") for w in range(2)])
        confidence.append(value(uid + ":prospective"))
    exposure = np.asarray(exposure)
    result.update(
        verbal={w: exposure[:, w, :] for w in (0, 1)},
        familiarity=exposure.mean(axis=(1, 2)),
        truth=np.asarray(truth).mean(axis=1),
        prospective=np.asarray(confidence),
        report_channel="generated_category_secondary",
    )
    return result


def distribution_diagnostic(units, tasks, rows):
    """Describe all study reports, plus held-out expected/generated averages."""
    ids = {u["unit_id"] for u in units}
    test = {u["unit_id"] for u in units if u["split"] == "test"}
    families = defaultdict(list)
    for task in tasks:
        if task["unit_id"] not in ids or not task["options"]:
            continue
        row = rows[task["task_id"]]
        probs = row["option_probabilities"]
        entropy = -sum(p * math.log(p) for p in probs.values() if p) / math.log(len(probs))
        families[task["task"]].append({
            "label": row["response"], "valid": row["valid_label"],
            "expected": row["expected_score"],
            "decoded": task["option_values"].get(row["response"]),
            "test": task["unit_id"] in test, "entropy": entropy, "mass": row["option_mass"],
            "prefix_argmax": max(probs, key=probs.get),
        })

    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    return {name: {
        "n": len(values), "valid": sum(r["valid"] for r in values),
        "generated_labels": dict(Counter(r["label"] for r in values)),
        "mean_normalized_entropy": mean(r["entropy"] for r in values),
        "mean_allowed_prefix_mass": mean(r["mass"] for r in values),
        "greedy_prefix_argmax_agreement": mean(r["label"] == r["prefix_argmax"] for r in values),
        "test_expected_mean": mean(r["expected"] for r in values if r["test"]),
        "test_decoded_mean_valid_labels": mean(r["decoded"] for r in values if r["test"]),
        "test_decoded_n": sum(r["test"] and r["decoded"] is not None for r in values),
    } for name, values in families.items()}


def fit_verbal_only(units, behavior, *, weights, seed=2026102817):
    """Same primary L2 grid and validation rule, on secondary verbal features."""
    import numpy as np
    from analysis.refit_auc import fit_selected_readout
    from analysis.natural_models import safe_auc
    from exposurelab.io import stable_seed
    labels = np.asarray([u["detected_affirmative_evidence"] for u in units])
    splits = np.asarray([u["split"] for u in units])
    first, second = behavior["verbal"][0], behavior["verbal"][1]
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Incomplete generated verbal features; no zero fill or silent case deletion.")
    report, scores, model = fit_selected_readout(
        [("three_reports", first)], labels, splits, np.ones(len(units), dtype=bool), weights,
        seed=stable_seed(seed, "natural_readout") % (2**32 - 1), return_estimator=True)
    transferred = model.predict_proba(second)[:, 1]
    return {
        "auc": report["test_auc"],
        "transfer_auc": safe_auc(labels, transferred, weights, splits == "test"),
        "selection": report,
    }


def paired_format_quality(units, expected, decoded, grades, *, weights=None):
    """Paired native-minus-completion contrasts with explicit missing bounds."""
    import numpy as np
    weights = np.ones(len(units)) if weights is None else np.asarray(weights)
    test = np.asarray([u["split"] == "test" for u in units])
    eligible = test & np.asarray([u["accuracy_eligible"] for u in units])
    metrics, coverage = {}, {}

    def mean(values, mask):
        mask = mask & (weights > 0)
        return float(np.average(values[mask], weights=weights[mask])) if mask.any() else None

    for stage in ("sft", "rlvr"):
        left, right = "completion_" + stage, "native_" + stage
        a, b = grades[left], grades[right]
        ca, cb = expected[left]["prospective"], expected[right]["prospective"]
        da, db = decoded[left]["prospective"], decoded[right]["prospective"]
        resolved = eligible & np.isfinite(a) & np.isfinite(b)
        valid = test & np.isfinite(da) & np.isfinite(db)
        key = stage + "/native_minus_completion/"
        metrics[key + "expected_confidence"] = mean(cb - ca, test)
        metrics[key + "decoded_confidence_valid_pairs"] = mean(db - da, valid)
        metrics[key + "reference_accuracy_common_resolved"] = mean(b - a, resolved)
        metrics[key + "reference_brier_common_resolved"] = mean((cb - b)**2 - (ca - a)**2, resolved)
        for kind, x, y, mask in (
                ("decoded_confidence", da, db, test), ("reference_accuracy", a, b, eligible)):
            lower = np.where(np.isfinite(y), y, 0) - np.where(np.isfinite(x), x, 1)
            upper = np.where(np.isfinite(y), y, 1) - np.where(np.isfinite(x), x, 0)
            metrics[key + kind + "_missing_lower"] = mean(lower, mask)
            metrics[key + kind + "_missing_upper"] = mean(upper, mask)
        coverage[stage] = {
            "test_units": int(test.sum()), "accuracy_eligible": int(eligible.sum()),
            "paired_resolved_answers": int(resolved.sum()), "paired_valid_decoded_confidence": int(valid.sum()),
        }
    return {"metrics": metrics, "coverage": coverage}
