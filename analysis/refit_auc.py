"""Paired AUC diagnostics that refit and select readouts in every resample.

These candidate intervals require coverage simulations before confirmatory use.
Unit weights are shared across methods and runs, including train/validation/test
units; independent run resampling represents the observed continued-training runs.
"""

from collections import Counter, defaultdict
import math
import random
import statistics
import time
import warnings

from analysis.auc_intervals import weighted_auc
from analysis.crossed_intervals import quantile

REGULARIZATION = (.0001, .001, .01, .1, 1., 10.)


def fit_selected_readout(variants, labels, splits, usable, weights, *,
                         regularization=REGULARIZATION, seed=20261026,
                         return_estimator=False):
    """Weighted fitting/selection is equivalent to integer row replication."""
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels, splits, usable, weights = (
        np.asarray(labels), np.asarray(splits), np.asarray(usable), np.asarray(weights, dtype=float))
    if (labels.ndim != 1 or any(value.shape != labels.shape for value in (splits, usable, weights))
            or not set(labels.tolist()) <= {0, 1} or usable.dtype != bool
            or set(splits.tolist()) != {"train", "validation", "test"}
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not regularization or any(not math.isfinite(c) or c <= 0 for c in regularization)
            or not variants or len({name for name, _ in variants}) != len(variants)):
        raise ValueError("Invalid aligned readout inputs or regularization grid.")
    masks = {split: (splits == split) & usable & (weights > 0)
             for split in ("train", "validation", "test")}
    for split, mask in masks.items():
        if set(labels[mask]) != {0, 1}:
            raise ValueError(f"Positive weight in both classes is required on {split}.")
    best, candidates = None, []
    for name, features in variants:
        x = np.asarray(features)
        if x.ndim != 2 or x.shape[0] != len(labels) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Invalid readout feature matrix.")
        train, validation = masks["train"], masks["validation"]
        # Solve the same L2-logistic objective in the smaller dimension. Using
        # weighted sample count keeps this choice identical under row expansion.
        dual = bool(x.shape[1] > weights[train].sum())
        for c in regularization:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, solver="liblinear", dual=dual, max_iter=4000,
                                   tol=1e-6, random_state=seed))
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(
                    x[train], labels[train],
                    standardscaler__sample_weight=weights[train],
                    logisticregression__sample_weight=weights[train])
            scores = model.predict_proba(x[validation])[:, 1]
            value = weighted_auc(labels[validation].tolist(), scores.tolist(),
                                 weights[validation].tolist())
            candidates.append({"variant": name, "C": c, "dual": dual, "validation_auc": value})
            # Fixed tie break: input variant order, then input regularization order.
            if best is None or value > best[0]:
                best = value, name, c, model, x
    validation_auc, name, c, model, features = best
    scores = model.predict_proba(features)[:, 1]
    test = masks["test"]
    report = {
        "selected_variant": name, "C": c, "validation_auc": validation_auc,
        "test_auc": weighted_auc(labels[test].tolist(), scores[test].tolist(), weights[test].tolist()),
        "selection_candidates": candidates,
        "split_weight": {split: float(weights[mask].sum()) for split, mask in masks.items()},
    }
    if return_estimator:
        return report, scores, model
    return report, scores


def resample_weights(unit_ids, splits, strata, unit_rng, run_ids, run_rng):
    """Stratified entity-bundle sampling and an independent run bootstrap."""
    import numpy as np
    if (len(set(unit_ids)) != len(unit_ids) or set(unit_ids) != set(strata)
            or len(splits) != len(unit_ids) or len(set(run_ids)) != len(run_ids) or not run_ids):
        raise ValueError("Units, splits, strata and runs must be complete and unique.")
    groups = defaultdict(list)
    for index, (uid, split) in enumerate(zip(unit_ids, splits, strict=True)):
        groups[split, strata[uid]].append(index)
    weights = np.zeros(len(unit_ids), dtype=int)
    for indices in groups.values():
        for index in unit_rng.choices(indices, k=len(indices)):
            weights[index] += 1
    return weights, Counter(run_rng.choices(run_ids, k=len(run_ids)))


def paired_refit_intervals(panels, unit_strata, comparisons, *, draws=200, seed=20261026,
                           regularization=REGULARIZATION, maximum_seconds=None):
    """Refit all compared methods using the same resampled entity bundles.

    Each panel has ordered unit_ids, splits, labels, usable, and methods, whose
    values are ordered (variant_name, feature_matrix) pairs. Strata should come
    from the frozen design (e.g. relation and base cell), not observed scores.
    """
    import numpy as np
    from scipy.stats import t

    if len(panels) < 2 or draws < 2 or not comparisons or len(set(comparisons)) != len(comparisons):
        raise ValueError("Need multiple runs, bootstrap draws and unique paired comparisons.")
    run_ids = sorted(panels)
    reference = panels[run_ids[0]]
    unit_ids, splits = list(reference["unit_ids"]), list(reference["splits"])
    methods = sorted({method for pair in comparisons for method in pair})
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in comparisons):
        raise ValueError("Every comparison must contain two different methods.")
    for run in run_ids:
        panel = panels[run]
        if (list(panel["unit_ids"]) != unit_ids or list(panel["splits"]) != splits
                or not set(methods) <= set(panel["methods"])):
            raise ValueError("Runs must share ordered entity bundles, splits and compared methods.")
    # Validate the full randomization frame before fitting any readout.
    resample_weights(unit_ids, splits, unit_strata, random.Random(seed), run_ids, random.Random(seed + 1))
    started = time.monotonic()
    fits = 0
    selection_counts = {run: {method: Counter() for method in methods} for run in run_ids}

    def fit(run, method, weights):
        nonlocal fits
        if maximum_seconds is not None and time.monotonic() - started > maximum_seconds:
            raise TimeoutError("Full-pipeline AUC diagnostic exceeded its time bound.")
        panel = panels[run]
        report, _ = fit_selected_readout(
            panel["methods"][method], panel["labels"], panel["splits"], panel["usable"], weights,
            regularization=regularization, seed=seed)
        fits += len(report["selection_candidates"])
        return report

    unit_weights = np.ones(len(unit_ids), dtype=int)
    original = {run: {method: fit(run, method, unit_weights) for method in methods} for run in run_ids}
    estimates = {
        pair: {run: original[run][pair[0]]["test_auc"] - original[run][pair[1]]["test_auc"]
               for run in run_ids} for pair in comparisons}
    samples = {pair: [] for pair in comparisons}
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    for _ in range(draws):
        weights, run_counts = resample_weights(
            unit_ids, splits, unit_strata, unit_rng, run_ids, run_rng)
        fitted = {}
        for run in sorted(run_counts):
            fitted[run] = {}
            for method in methods:
                report = fit(run, method, weights)
                fitted[run][method] = report["test_auc"]
                selection_counts[run][method][(report["selected_variant"], report["C"])] += 1
        for left, right in comparisons:
            samples[left, right].append(sum(
                count * (fitted[run][left] - fitted[run][right])
                for run, count in run_counts.items()) / len(run_ids))
    results = []
    for pair in comparisons:
        point = statistics.mean(estimates[pair].values())
        values = samples[pair]
        se = statistics.stdev(values) * math.sqrt(len(run_ids) / (len(run_ids) - 1))
        width = float(t.ppf(.975, len(run_ids) - 1)) * se
        results.append({
            "left": pair[0], "right": pair[1], "estimate": point,
            "run_estimates": estimates[pair],
            "crossed_refit_percentile_95": [quantile(values, .025), quantile(values, .975)],
            "candidate_centered_t_95": [point - width, point + width],
            "candidate_corrected_standard_error": se,
            "bootstrap_estimates": values,
        })
    return {
        "status": "candidate_full_pipeline_refit_diagnostic",
        "results": results, "original_fits": original,
        "selection_counts": {
            run: {method: [{"variant": variant, "C": c, "draws": count}
                           for (variant, c), count in sorted(counts.items())]
                  for method, counts in per_method.items()}
            for run, per_method in selection_counts.items()},
        "draws": draws, "seed": seed, "runs": len(run_ids), "unit_bundles": len(unit_ids),
        "model_fits": fits, "elapsed_seconds": time.monotonic() - started,
        "method": "Resample entity bundles within split/design strata using shared weights "
                  "across runs and methods; independently resample runs; refit weighted "
                  "standardization and every candidate readout, reselect on weighted validation "
                  "AUC, and evaluate on the same weighted held-out entities.",
        "limitations": [
            "Candidate intervals require coverage and multiplicity simulations before main-study use.",
            "A finite-run t correction is not distribution-free and may fail with skewed run effects.",
            "The method conditions on the frozen feature definitions, design and readout search grid.",
        ],
    }
