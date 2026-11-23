"""Paired post hoc summaries of complete saved measurements, with no fitting."""
import numpy as np

from analysis.expanded_statistics import ScalarBootstrap, summarize
from exposurelab.design import assigned_cell


CONTRASTS = {
    "F4_minus_F0": np.array([-.5, .5, 0, -.5, .5, 0]),
    "F16_minus_F0": np.array([-.5, 0, .5, -.5, 0, .5]),
    "F16_minus_F4": np.array([0, -.5, .5, 0, -.5, .5]),
}


class ReviewBootstrap(ScalarBootstrap):
    """Original weights/estimands with explicit finite contractions.

    Avoid platform BLAS status-flag warnings for these small bounded matrices.
    The contractions below implement the same weighted sums as cells_for.
    """
    def cells_for(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (6, len(self.units)) or np.isinf(values).any():
            raise ValueError("Require one finite-or-missing measurement per unit/run.")
        points = np.full((6, len(self.relations), 6), np.nan)
        samples = np.full((self.draws, 6, len(self.relations), 6), np.nan)
        valid_counts = np.zeros_like(points, dtype=np.int32)
        for relation, indices, mapped in self.groups:
            data = values[:, indices]
            valid = np.isfinite(data)
            weights = self.weights[:, indices].astype(float)
            numerators = np.einsum("bi,ri->br", weights, np.where(valid, data, 0), optimize=False)
            denominators = np.einsum("bi,ri->br", weights, valid.astype(float), optimize=False)
            if not np.isfinite(numerators).all() or not np.isfinite(denominators).all():
                raise ValueError("Nonfinite weighted sums of bounded input measurements.")
            for run, cell in enumerate(mapped):
                count = int(valid[run].sum())
                valid_counts[run, relation, cell] = count
                if count:
                    points[run, relation, cell] = float(data[run, valid[run]].mean())
                np.divide(numerators[:, run], denominators[:, run],
                          out=samples[:, run, relation, cell], where=denominators[:, run] > 0)
        return points, samples, valid_counts


def descriptive(result):
    output = summarize(*result)
    output.pop("approximate_two_sided_p", None)
    return output


def original_summary(engine, values):
    """One original checkpoint: resample units, never checkpoint/run identities."""
    values = np.asarray(values, dtype=float)
    points, samples = [], []
    for _, indices, _ in engine.groups:
        finite = np.isfinite(values[indices])
        denominator = np.einsum("bi,i->b", engine.weights[:, indices], finite.astype(float), optimize=False)
        numerator = np.einsum("bi,i->b", engine.weights[:, indices], np.where(finite, values[indices], 0),
                              optimize=False)
        draws = np.full(engine.draws, np.nan)
        np.divide(numerator, denominator, out=draws, where=denominator > 0)
        points.append(float(values[indices][finite].mean()) if finite.any() else np.nan)
        samples.append(draws)
    point, draws = float(np.mean(points)), np.mean(samples, axis=0)
    failed = int((~np.isfinite(draws)).sum())
    return {
        "estimate": point if np.isfinite(point) else None,
        "available_units": int(np.isfinite(values).sum()), "total_units": len(values),
        "checkpoints": 1, "bootstrap_draws": engine.draws, "failed_draws": failed,
        "status": "complete" if not failed and np.isfinite(point) else "incomplete_available_case_uncertainty",
        "unit_percentile_95": np.quantile(draws, [.025, .975]).tolist() if not failed else None,
        "uncertainty_scope": "unit-only; conditions on the single original checkpoint",
    }


def scalar_report(engine, trained, original):
    cells = engine.cells_for(trained)
    original_cells = engine.cells_for(np.broadcast_to(original, trained.shape))
    result = {
        "original32B": original_summary(engine, original),
        "trained": descriptive(engine.contrast(cells, np.full(6, 1/6))),
        "continued_minus_original": descriptive(engine.difference(
            engine.contrast(cells, np.full(6, 1/6)),
            engine.contrast(original_cells, np.full(6, 1/6)))),
        "cells": [], "doses": [], "contrasts": {}, "paired_contrast_changes": {},
    }
    for cell_index, cell in enumerate(engine.cells):
        coefficient = np.eye(6)[cell_index]
        summary = descriptive(engine.contrast(cells, coefficient))
        summary.update(
            entity_dose=cell[0], fact_dose=cell[1],
            available_observations=int(cells[2][:, :, cell_index].sum()),
            total_observations=len(engine.units),
        )
        result["cells"].append(summary)
    for dose_index, dose in enumerate((0, 4, 16)):
        coefficient = np.zeros(6)
        coefficient[[dose_index, dose_index+3]] = .5
        summary = descriptive(engine.contrast(cells, coefficient))
        summary.update(
            fact_dose=dose,
            available_observations=int(cells[2][:, :, [dose_index, dose_index+3]].sum()),
            total_observations=2*len(engine.units),
        )
        result["doses"].append(summary)
    for name, coefficient in CONTRASTS.items():
        result["contrasts"][name] = descriptive(engine.contrast(cells, coefficient))
        result["paired_contrast_changes"][name] = descriptive(engine.difference(
            engine.contrast(cells, coefficient),
            engine.contrast(original_cells, coefficient)))
    result["trained"].update(
        available_observations=int(np.isfinite(trained).sum()),
        total_observations=int(trained.size))
    return result


def weighted_auc_parts(positive, negative, positive_weights, negative_weights):
    """Tie-correct AUC and conservative missing-score bounds per weighted sample.

    Every missing pair contributes [0, 1] to the full-cohort bound. These are
    conservative rank bounds; they do not pretend all extreme pair rankings
    can simultaneously be achieved by one imputed score.
    """
    positive, negative = np.asarray(positive), np.asarray(negative)
    wp, wn = np.asarray(positive_weights, float), np.asarray(negative_weights, float)
    valid_p, valid_n = np.isfinite(positive), np.isfinite(negative)
    pair_valid = valid_p[:, None] & valid_n[None, :]
    kernel = (positive[:, None] > negative[None, :]).astype(float)
    kernel += .5 * (positive[:, None] == negative[None, :])
    kernel *= pair_valid
    numerator = (np.einsum("bi,ij->bj", wp, kernel, optimize=False) * wn).sum(axis=-1)
    valid_pairs = (np.einsum("bi,i->b", wp, valid_p.astype(float), optimize=False)
                   * np.einsum("bi,i->b", wn, valid_n.astype(float), optimize=False))
    all_pairs = wp.sum(axis=-1) * wn.sum(axis=-1)
    available = np.full_like(numerator, np.nan)
    np.divide(numerator, valid_pairs, out=available, where=valid_pairs > 0)
    lower = numerator / all_pairs
    upper = (numerator + all_pairs - valid_pairs) / all_pairs
    return available, lower, upper


def auc_report(engine, trained, original, positive_doses=(4, 16)):
    """Average within relation/entity/run AUCs; reuse unit/run resamples."""
    points = {key: np.zeros(6) for key in ("available", "lower", "upper")}
    samples = {key: np.zeros((engine.draws, 6)) for key in points}
    baseline_points = np.zeros(6)
    baseline_samples = np.zeros((engine.draws, 6))
    strata = []
    for run in range(6):
        cells = np.asarray([assigned_cell(engine.design, unit, run) for unit in engine.units])
        for relation in engine.relations:
            same_relation = np.array([u.relation == relation for u in engine.units])
            for entity in (64, 256):
                eligible = same_relation & (cells[:, 0] == entity)
                pos = np.flatnonzero(eligible & np.isin(cells[:, 1], positive_doses))
                neg = np.flatnonzero(eligible & (cells[:, 1] == 0))
                if not len(pos) or not len(neg):
                    raise ValueError("A required AUC stratum lacks one exposure class.")
                wp = np.vstack((np.ones(len(pos)), engine.weights[:, pos]))
                wn = np.vstack((np.ones(len(neg)), engine.weights[:, neg]))
                calculated = weighted_auc_parts(trained[run, pos], trained[run, neg], wp, wn)
                baseline = weighted_auc_parts(original[pos], original[neg], wp, wn)[0]
                for key, values in zip(points, calculated):
                    points[key][run] += values[0] / (2 * len(engine.relations))
                    samples[key][:, run] += values[1:] / (2 * len(engine.relations))
                baseline_points[run] += baseline[0] / (2 * len(engine.relations))
                baseline_samples[:, run] += baseline[1:] / (2 * len(engine.relations))
                strata.append({
                    "run": run, "relation": relation, "entity_dose": entity,
                    "positive_units": len(pos), "negative_units": len(neg),
                    "valid_positive_units": int(np.isfinite(trained[run, pos]).sum()),
                    "valid_negative_units": int(np.isfinite(trained[run, neg]).sum()),
                    "auc": float(calculated[0][0]) if np.isfinite(calculated[0][0]) else None,
                })
    def result(key):
        runs = points[key]
        return descriptive((runs.mean(), (samples[key] * engine.run_weights).sum(axis=1), runs))
    difference_runs = points["available"] - baseline_points
    difference_draws = ((samples["available"] - baseline_samples) * engine.run_weights).sum(axis=1)
    # Original assignments are diagnostic counterfactual labels, not observed
    # exposure histories and not six independently trained baseline checkpoints.
    base_draws = baseline_samples.mean(axis=1)
    failed = int((~np.isfinite(base_draws)).sum())
    return {
        "positive_fact_doses": list(positive_doses), "negative_fact_dose": 0,
        "score_direction": "higher means nonzero exposure; fixed before this analysis",
        "estimand": "equal mean of within-relation/entity-dose AUCs, then of trained runs",
        "available_case": result("available"),
        "missing_score_bounds": {"lower": result("lower"), "upper": result("upper")},
        "continued_minus_original": descriptive(
            (difference_runs.mean(), difference_draws, difference_runs)),
        "original_counterbalanced_assignment_diagnostic": {
            "estimate": float(baseline_points.mean()) if np.isfinite(baseline_points).all() else None,
            "checkpoints": 1, "failed_draws": failed,
            "unit_percentile_95": np.quantile(base_draws, [.025, .975]).tolist() if not failed else None,
            "scope": "single original checkpoint; assigned labels only, not its observed exposure",
        },
        "strata": strata,
    }


def paired_conditional_rate(engine, event, conditioning):
    """Conditional rate per run/dose; pool units with fixed relation weights.

    Conditioning on elicited correctness changes cohort size. Weight each unit
    equally within fixed relation/frame strata, and compute the pooled ratio
    instead of averaging undefined relation-conditional rates.
    """
    output = []
    assignments = np.array([[assigned_cell(engine.design, u, run)[1] for u in engine.units]
                            for run in range(6)])
    for dose in (0, 4, 16):
        for correct in (0, 1):
            eligible = (assignments == dose) & (conditioning == correct)
            denominator = eligible.sum(axis=1)
            runs = np.divide((event * eligible).sum(axis=1), denominator,
                             out=np.full(6, np.nan), where=denominator > 0)
            weighted_denominator = np.einsum("bi,ri->br", engine.weights, eligible.astype(float),
                                              optimize=False)
            weighted_numerator = np.einsum("bi,ri->br", engine.weights, event * eligible,
                                            optimize=False)
            draws_by_run = np.divide(weighted_numerator, weighted_denominator,
                                     out=np.full_like(weighted_numerator, np.nan, dtype=float),
                                     where=weighted_denominator > 0)
            sample = (draws_by_run * engine.run_weights).sum(axis=1)
            result = descriptive((runs.mean(), sample, runs))
            result.update(fact_dose=dose, independently_elicited_free_correct=correct,
                          denominator_by_run=denominator.tolist(),
                          abstained_by_run=(event * eligible).sum(axis=1).astype(int).tolist(),
                          weighting="equal trained-run mean of conditional unit ratios; fixed balanced frame")
            output.append(result)
    return output
