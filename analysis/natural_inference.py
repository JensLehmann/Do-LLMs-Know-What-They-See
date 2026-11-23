"""Paired block resampling across fixed released checkpoints, with full refits."""
import math
import multiprocessing as mp
from statistics import NormalDist
import time

from analysis.natural_models import block_weights, fit_incremental_models, fit_readouts
from exposurelab.io import stable_seed

_UNITS = None
_PANELS = None
_SEED = None
_LIMIT = None


def summarize(point, samples):
    import numpy as np
    valid = [x for x in samples if x is not None and math.isfinite(x)]
    result = {"estimate": point, "draws": len(samples), "defined_draws": len(valid),
              "undefined_draws": len(samples) - len(valid)}
    if point is None or len(valid) != len(samples) or len(valid) < 2:
        return {**result, "status": "interval_undefined_no_draws_discarded",
                "standard_error": None, "normal_95": None, "percentile_95": None}
    error = float(np.std(valid, ddof=1))
    width = NormalDist().inv_cdf(.975) * error
    return {**result, "status": "complete", "standard_error": error,
            "normal_95": [point - width, point + width],
            "percentile_95": [float(np.quantile(valid, .025)), float(np.quantile(valid, .975))]}


def stage_fit(units, panel, weights, seed):
    report, predictions = fit_readouts(
        units, panel["feature"], panel.get("behavior"), weights=weights, seed=seed)
    metrics = {"readout/" + name: value for name, value in report["metrics"].items()}
    selection = {name: {"variant": row["selected_variant"], "C": row["C"]}
                 for name, row in report["selection"].items()}
    if panel.get("behavior") is not None:
        incremental = fit_incremental_models(units, panel["behavior"], weights=weights)
        metrics.update({"incremental/" + name: value for name, value in incremental["metrics"].items()})
        report["incremental"] = incremental
        report["model_fits"] += incremental["model_fits"]
        selection.update({
            "regression/" + target: {k: v for k, v in values.items() if k.endswith("_alpha")}
            for target, values in incremental["models"].items()})
    return {"metrics": metrics, "selection": selection,
            "model_fits": report["model_fits"], "details": report}, predictions


def combined_metrics(stages):
    result = {stage + "/" + name: value for stage, r in stages.items()
              for name, value in r["metrics"].items()}
    if "base" in stages and "rlvr" in stages:
        a, b = stages["base"]["metrics"], stages["rlvr"]["metrics"]
        for metric in sorted(a.keys() & b.keys()):
            result["rlvr_minus_base/" + metric] = (
                b[metric] - a[metric] if a[metric] is not None and b[metric] is not None else None)
    return result


def _initialize():
    global _LIMIT
    from threadpoolctl import threadpool_limits
    _LIMIT = threadpool_limits(limits=1)


def _draw(index):
    import numpy as np
    started = time.monotonic()
    try:
        weights = block_weights(_UNITS, np.random.default_rng(stable_seed(_SEED, "natural_refit", index)))
        stages = {}
        for stage, panel in _PANELS.items():
            report, _ = stage_fit(_UNITS, panel, weights, _SEED)
            report.pop("details")
            stages[stage] = report
        return {"draw": index, "status": "complete", "metrics": combined_metrics(stages),
                "selection": {s: r["selection"] for s, r in stages.items()},
                "model_fits": sum(r["model_fits"] for r in stages.values()),
                "seconds": time.monotonic() - started}
    except Exception as error:
        return {"draw": index, "status": "failed_preserved", "error": repr(error),
                "seconds": time.monotonic() - started}


def predictive_refits(units, panels, *, draws=1000, workers=32, seed=2026102817,
                      maximum_seconds=18000, progress=None):
    """No resampling of model stages; every stage uses identical block weights."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    global _UNITS, _PANELS, _SEED
    if draws < 2 or workers < 1 or not panels:
        raise ValueError("Positive worker count, at least two draws and panels are required.")
    _UNITS, _PANELS, _SEED = units, panels, seed
    started = time.monotonic()
    points, scores = {}, {}
    with threadpool_limits(limits=1):
        for stage, panel in panels.items():
            points[stage], predictions = stage_fit(units, panel, np.ones(len(units)), seed)
            scores[stage] = {name: {k: v.tolist() for k, v in values.items()}
                             for name, values in predictions.items()}
            if progress:
                progress({"phase": "point", "stage": stage, "result": points[stage],
                          "scores": scores[stage]})
    point_metrics = combined_metrics(points)
    completed = {}
    with threadpool_limits(limits=1), mp.get_context("fork").Pool(
            processes=workers, initializer=_initialize) as pool:
        iterator = pool.imap_unordered(_draw, range(draws), chunksize=1)
        while len(completed) < draws:
            if time.monotonic() - started > maximum_seconds:
                raise TimeoutError("Natural full-refit time bound reached; retain completed draws.")
            try:
                result = iterator.next(timeout=30)
            except mp.TimeoutError:
                if progress:
                    progress({"phase": "waiting", "completed_draws": len(completed)})
                continue
            if result["draw"] in completed:
                raise ValueError("Duplicate bootstrap draw.")
            completed[result["draw"]] = result
            if progress:
                progress({"phase": "draw", "result": result})
    ordered = [completed[i] for i in range(draws)]
    results = {
        key: summarize(value, [r.get("metrics", {}).get(key) for r in ordered])
        for key, value in point_metrics.items()
    }
    return {
        "status": "complete_refit_computation_with_explicit_undefined_metrics",
        "points": points, "point_scores": scores, "results": results,
        "draws": draws, "workers": workers, "seed": seed,
        "failed_draws": [{"draw": r["draw"], "error": r["error"]}
                         for r in ordered if r["status"] != "complete"],
        "model_fits": sum(r.get("model_fits", 0) for r in ordered)
                      + sum(r["model_fits"] for r in points.values()),
        "elapsed_seconds": time.monotonic() - started,
        "interpretation": "Paired entity/alias-block uncertainty conditional on fixed released checkpoints. No failed draw is discarded to form an interval.",
    }


def normal_test(estimate, se, *, test, boundary):
    if estimate is None or se is None:
        return None
    if not math.isfinite(estimate) or not math.isfinite(se) or se < 0:
        raise ValueError("Finite estimate and nonnegative standard error required.")
    normal = NormalDist()
    if test == "superiority":
        return (1 - normal.cdf((estimate - boundary) / se)) if se > 0 else float(estimate <= boundary)
    if test == "equivalence":
        lo, hi = boundary
        if se == 0:
            return float(not lo < estimate < hi)
        return max(1 - normal.cdf((estimate - lo) / se), normal.cdf((estimate - hi) / se))
    raise ValueError("Unknown decision test.")


def holm_family(components, *, alpha=.05, controls_usable=True):
    """All four declared components must exist; unavailable is never a pass."""
    if len(components) != 4 or len({c["name"] for c in components}) != 4:
        raise ValueError("Exactly four unique H3 components are required.")
    rows = []
    for c in components:
        p = normal_test(c["estimate"], c["standard_error"], test=c["test"], boundary=c["boundary"])
        rows.append({**c, "raw_p": p, "holm_p": None, "passes": False})
    if all(r["raw_p"] is not None for r in rows):
        previous = 0.
        for rank, i in enumerate(sorted(range(4), key=lambda i: rows[i]["raw_p"])):
            value = min(1., max(previous, (4 - rank) * rows[i]["raw_p"]))
            rows[i].update(holm_p=value, passes=value <= alpha)
            previous = value
    return {"status": "complete_family" if all(r["raw_p"] is not None for r in rows) else "incomplete_component",
            "components": rows, "controls_usable": controls_usable,
            "joint_h3_supported": controls_usable and all(r["passes"] for r in rows),
            "family_alpha": alpha}
