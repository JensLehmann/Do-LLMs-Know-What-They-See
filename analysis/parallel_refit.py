"""Execute the fixed readout refits in parallel, preserving draw order and seeds."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path
import random
import statistics
import time

from analysis import refit_auc
from analysis.crossed_intervals import quantile
from exposurelab.io import file_digest

_PANELS = None
_METHODS = None
_REGULARIZATION = None
_SEED = None
_DEADLINE = None
_THREAD_LIMITER = None


def _initialize(panels, methods, regularization, seed, deadline):
    global _PANELS, _METHODS, _REGULARIZATION, _SEED, _DEADLINE, _THREAD_LIMITER
    from threadpoolctl import threadpool_limits

    _THREAD_LIMITER = threadpool_limits(limits=1)
    _PANELS, _METHODS, _REGULARIZATION, _SEED, _DEADLINE = (
        panels, methods, regularization, seed, deadline)


def _fit_job(job):
    import numpy as np

    index, weights, run_ids = job
    reports, fits = {}, 0
    if weights is None:
        weights = np.ones(len(_PANELS[run_ids[0]]["unit_ids"]), dtype=int)
    for run in sorted(run_ids):
        panel = _PANELS[run]
        reports[run] = {}
        for method in _METHODS:
            if _DEADLINE is not None and time.monotonic() > _DEADLINE:
                raise TimeoutError("No new readout fit may start after the fixed CPU time bound.")
            report, _ = refit_auc.fit_selected_readout(
                panel["methods"][method], panel["labels"], panel["splits"], panel["usable"], weights,
                regularization=_REGULARIZATION, seed=_SEED)
            fits += len(report["selection_candidates"])
            reports[run][method] = report
    return index, reports, fits


def paired_refit_intervals_parallel(panels, unit_strata, comparisons, *, draws=1000,
                                   seed=20261026, regularization=refit_auc.REGULARIZATION,
                                   workers=8, start_method="fork", maximum_seconds=None,
                                   progress=None):
    """Use the unchanged selector and serial helper's exact resampling plans.

    The parent receives results in draw order. A failed fit aborts the operation;
    there are no replacement draws or partial-success intervals. Linux production
    can use fork to share read-only feature memory; spawn is supported for small
    portable validation fixtures.
    """
    import numpy as np
    from scipy.stats import t

    if (len(panels) < 2 or draws < 2 or not comparisons or len(set(comparisons)) != len(comparisons)
            or type(workers) is not int or not 1 <= workers <= 32
            or start_method not in ("fork", "spawn")
            or (maximum_seconds is not None and maximum_seconds <= 0)):
        raise ValueError("Invalid run/draw, worker, or time-bound configuration.")
    run_ids = sorted(panels)
    reference = panels[run_ids[0]]
    unit_ids, splits = list(reference["unit_ids"]), list(reference["splits"])
    methods = sorted({method for pair in comparisons for method in pair})
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in comparisons):
        raise ValueError("Every comparison must contain two different methods.")
    frozen = {}
    for run in run_ids:
        panel = panels[run]
        if (list(panel["unit_ids"]) != unit_ids or list(panel["splits"]) != splits
                or not set(methods) <= set(panel["methods"])):
            raise ValueError("Runs must share the exact ordered unit and method frame.")
        frozen[run] = {**panel, "methods": {}}
        for method in methods:
            variants = []
            for name, matrix in panel["methods"][method]:
                view = np.asarray(matrix).view()
                view.flags.writeable = False
                variants.append((name, view))
            frozen[run]["methods"][method] = variants
    refit_auc.resample_weights(
        unit_ids, splits, unit_strata, random.Random(seed), run_ids, random.Random(seed + 1))
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    plans = [refit_auc.resample_weights(unit_ids, splits, unit_strata, unit_rng, run_ids, run_rng)
             for _ in range(draws)]
    started = time.monotonic()
    deadline = None if maximum_seconds is None else started + maximum_seconds
    original, fits = {}, 0
    selection_counts = {run: {method: Counter() for method in methods} for run in run_ids}
    samples = {pair: [] for pair in comparisons}
    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context(start_method),
        initializer=_initialize, initargs=(frozen, methods, regularization, seed, deadline))
    try:
        jobs = [(run, None, [run]) for run in run_ids]
        for run, reports, fit_count in executor.map(_fit_job, jobs):
            original[run] = reports[run]
            fits += fit_count
            if progress is not None:
                progress({"phase": "reference", "completed": len(original), "total": len(run_ids),
                          "model_fits": fits})
        estimates = {
            pair: {run: original[run][pair[0]]["test_auc"] - original[run][pair[1]]["test_auc"]
                   for run in run_ids} for pair in comparisons}
        jobs = [(i, weights, sorted(counts)) for i, (weights, counts) in enumerate(plans)]
        for expected_index, (index, reports, fit_count) in enumerate(executor.map(_fit_job, jobs)):
            if index != expected_index:
                raise RuntimeError("Bootstrap results arrived outside their fixed draw order.")
            fits += fit_count
            _, run_counts = plans[index]
            for run in sorted(run_counts):
                for method in methods:
                    report = reports[run][method]
                    selection_counts[run][method][report["selected_variant"], report["C"]] += 1
            for left, right in comparisons:
                # Preserve the serial helper's Counter insertion order and sum.
                samples[left, right].append(sum(
                    count * (reports[run][left]["test_auc"] - reports[run][right]["test_auc"])
                    for run, count in run_counts.items()) / len(run_ids))
            if progress is not None:
                progress({"phase": "bootstrap", "completed": index + 1, "total": draws,
                          "model_fits": fits})
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    results = []
    for pair in comparisons:
        point = statistics.mean(estimates[pair].values())
        values = samples[pair]
        if len(values) != draws:
            raise RuntimeError("The predictive bootstrap is incomplete.")
        se = statistics.stdev(values) * math.sqrt(len(run_ids) / (len(run_ids) - 1))
        width = float(t.ppf(.975, len(run_ids) - 1)) * se
        results.append({
            "left": pair[0], "right": pair[1], "estimate": point,
            "run_estimates": estimates[pair],
            "crossed_refit_percentile_95": [quantile(values, .025), quantile(values, .975)],
            "candidate_centered_t_95": [point - width, point + width],
            "candidate_corrected_standard_error": se, "bootstrap_estimates": values,
        })
    return {
        "status": "candidate_full_pipeline_refit_diagnostic",
        "results": results, "original_fits": original,
        "selection_counts": {
            run: {method: [{"variant": variant, "C": c, "draws": count}
                           for (variant, c), count in sorted(counts.items())]
                  for method, counts in per_method.items()} for run, per_method in selection_counts.items()},
        "draws": draws, "seed": seed, "runs": len(run_ids), "unit_bundles": len(unit_ids),
        "model_fits": fits, "elapsed_seconds": time.monotonic() - started,
        "workers": workers, "start_method": start_method, "threads_per_worker": 1,
        "fixed_readout_source_sha256": file_digest(Path(refit_auc.__file__)),
        "parallel_source_sha256": file_digest(Path(__file__)),
        "method": "Fixed weighted standardization, every candidate readout and validation selection "
                  "refitted in every draw. Exact serial unit/run plans, seed, candidate order and "
                  "summation order; only independent draw execution is parallel.",
        "limitations": [
            "The six-run t approximation retains the documented rare/skewed run-effect undercoverage.",
            "A failed or incomplete draw aborts the analysis; no successful-draw subset is reported.",
            "The method conditions on the frozen feature definitions, design and search grid.",
        ],
    }
