"""Compute checkpoint refit contributions early; combine only the complete family."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import multiprocessing
import random
import time

from analysis.main_inference import IncompleteBootstrap, analysis_seed, summarize_bootstrap
from analysis.refit_auc import resample_weights
from analysis.secondary_predictive_intervals import _fit_job, _initialize, predictive_metrics, selected_models
from exposurelab.io import digest


def sampling_plan(design, units, draws):
    """The exact joint plans used by the already validated full refit driver."""
    import numpy as np

    units = list(units)
    design.validate()
    if (len(units) != design.units or len({unit.unit_id for unit in units}) != len(units)
            or type(draws) is not int or draws < 2):
        raise ValueError("A complete distinct unit frame and at least two validation draws are required.")
    ids = [unit.unit_id for unit in units]
    splits = [unit.split for unit in units]
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    seed = analysis_seed("secondary_full_pipeline_refit")
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    plans = [resample_weights(ids, splits, strata, unit_rng, list(range(6)), run_rng)
             for _ in range(draws)]
    fingerprint = hashlib.sha256(digest({
        "units": [(unit.unit_id, unit.split, unit.relation, unit.base_cell) for unit in units],
        "seed": seed, "draws": draws, "runs": list(range(6)),
    }).encode())
    for weights, counts in plans:
        fingerprint.update(np.asarray(weights, dtype="<i8").tobytes())
        fingerprint.update(np.asarray([counts[run] for run in range(6)], dtype="<i8").tobytes())
    return plans, seed, fingerprint.hexdigest()


def checkpoint_contributions(design, units, run, checkpoint, original, layers, *,
                             expected_reference_report, draws=1000, workers=32,
                             maximum_seconds=7200, progress=None, start_method="fork"):
    """Cache exactly the draws in which this fixed treatment appears.

    No population interval is computed here. A missing or failed contribution
    remains incomplete; another draw or treatment cannot replace it.
    """
    units = list(units)
    if (type(run) is not int or run not in range(6) or type(workers) is not int
            or not 1 <= workers <= 32 or maximum_seconds <= 0
            or layers != [8, 16, 24, 32] or start_method not in {"fork", "spawn"}
            or checkpoint["primary"]["unit_ids"] != [unit.unit_id for unit in units]
            or list(checkpoint["primary"]["splits"]) != [unit.split for unit in units]):
        raise ValueError("The checkpoint contribution frame or execution bound differs.")
    plans, seed, plan_sha = sampling_plan(design, units, draws)
    required = [index for index, (_, counts) in enumerate(plans) if counts[run]]
    started = time.monotonic()
    context = {"design": design, "units": units, "checkpoints": {run: checkpoint},
               "original": original, "layers": layers, "deadline": started + maximum_seconds}
    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context(start_method),
        initializer=_initialize, initargs=(context,))
    contributions, fits = [], 0
    try:
        index, values, selections, count, reports = executor.submit(
            _fit_job, (-run - 1, None, [run])).result()
        if index != -run - 1 or set(values) != {run} or set(reports) != {run}:
            raise ValueError("Reference contribution identity differs.")
        reference = reports[run]
        for field in ("families", "relation_holdouts", "training_size_sensitivity",
                      "model_fits", "fit_seed", "readout_source_sha256"):
            if reference[field] != expected_reference_report.get(field):
                raise ValueError(f"Reference parity failed before checkpoint refits: run {run}, {field}")
        reference_values = values[run]
        fits += count
        jobs = [(index, plans[index][0], [run]) for index in required]
        for expected, result in zip(required, executor.map(_fit_job, jobs), strict=True):
            index, values, selections, count, _ = result
            if index != expected or set(values) != {run}:
                raise ValueError("A checkpoint contribution changed its global draw identity.")
            if set(values[run]) != set(reference_values):
                raise ValueError("A checkpoint draw omits a predictive metric.")
            fits += count
            contributions.append({"draw": index, "values": values[run], "selections": selections[run]})
            if progress:
                progress({"run": run, "completed": len(contributions), "required": len(required),
                          "global_draws": draws, "model_fits": fits})
    except Exception as error:
        raise IncompleteBootstrap(
            f"Checkpoint contributions incomplete; no replacement or successful subset: {error}") from error
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    if [item["draw"] for item in contributions] != required:
        raise IncompleteBootstrap("A required global-draw contribution is missing.")
    return {
        "status": "checkpoint_refit_contributions_complete_no_population_inference",
        "run": run, "draws": draws, "seed": seed, "sampling_plan_sha256": plan_sha,
        "unit_bundles": len(units), "required_contributions": len(required),
        "contributions": contributions, "reference_report": reference,
        "reference_values": reference_values, "model_fits": fits, "workers": workers,
        "seconds": time.monotonic() - started, "discarded_draws": 0,
    }


def combine_contributions(design, units, caches, *, draws=1000):
    """Produce the same joint vector only after all six complete caches exist."""
    units = list(units)
    if set(caches) != set(range(6)) or any(type(run) is not int for run in caches):
        raise IncompleteBootstrap("All six checkpoint contribution caches are required.")
    plans, seed, plan_sha = sampling_plan(design, units, draws)
    indexed, reference, selection_counts, selection_names = {}, {}, {}, {}
    metric_names, total_fits = None, 0
    for run in range(6):
        cache = caches[run]
        if (cache["status"] != "checkpoint_refit_contributions_complete_no_population_inference"
                or cache["run"] != run or cache["draws"] != draws or cache["seed"] != seed
                or cache["sampling_plan_sha256"] != plan_sha or cache["unit_bundles"] != len(units)
                or cache["discarded_draws"] != 0):
            raise IncompleteBootstrap("A checkpoint cache has a different frame or sampling plan.")
        required = [index for index, (_, counts) in enumerate(plans) if counts[run]]
        if ([item["draw"] for item in cache["contributions"]] != required
                or cache["required_contributions"] != len(required)
                or cache["model_fits"] != 390 * (1 + len(required))):
            raise IncompleteBootstrap("A checkpoint cache omits, duplicates or substitutes required work.")
        values = predictive_metrics(cache["reference_report"])
        if values != cache["reference_values"]:
            raise ValueError("A reference metric vector does not reproduce from its fitted report.")
        if metric_names is None:
            metric_names = set(values)
        if set(values) != metric_names:
            raise ValueError("Checkpoint caches do not share the complete metric vector.")
        reference[run] = values
        indexed[run] = {item["draw"]: item for item in cache["contributions"]}
        selection_counts[run] = {}
        selection_names[run] = set(selected_models(cache["reference_report"]))
        total_fits += cache["model_fits"]
    samples = {name: [] for name in sorted(metric_names)}
    for index, (_, counts) in enumerate(plans):
        for run in counts:
            item = indexed[run][index]
            if (set(item["values"]) != metric_names
                    or not all(math.isfinite(value) for value in item["values"].values())):
                raise IncompleteBootstrap("A cached contribution has incomplete or nonfinite metrics.")
            if set(item["selections"]) != selection_names[run]:
                raise IncompleteBootstrap("A cached contribution omits a required selection stage.")
            for name, choice in item["selections"].items():
                selection_counts[run].setdefault(name, Counter())[tuple(choice)] += 1
        for name in samples:
            samples[name].append(math.fsum(
                count * indexed[run][index]["values"][name] for run, count in counts.items()) / 6)
    summaries = {
        name: summarize_bootstrap(
            "secondary_predictive/" + name, {run: reference[run][name] for run in range(6)},
            values, draws=draws, unit_count=len(units), seed=seed)
        for name, values in samples.items()}
    return {
        "status": "complete_secondary_predictive_refit_vector",
        "results": summaries, "reference_reports": {run: caches[run]["reference_report"] for run in range(6)},
        "selection_counts": {
            run: {name: [{"variant": variant, "C": c, "draws": count}
                         for (variant, c), count in sorted(counts.items())]
                  for name, counts in methods.items()}
            for run, methods in selection_counts.items()},
        "draws": draws, "seed": seed, "runs": 6, "unit_bundles": len(units),
        "metrics": len(summaries), "model_fits": total_fits, "discarded_draws": 0,
        "sampling_plan_sha256": plan_sha, "independent_original_checkpoints": 1,
        "execution": "Identical fixed refits computed per completed checkpoint, then joined by global draw.",
        "limitations": [
            "Every one of the six fixed treatment caches is required before population inference.",
            "Unit/run sampling, selection and metric calculation match the full joint driver.",
            "The frozen six-run approximation retains its documented coverage limitations.",
            "Original-checkpoint views remain one checkpoint; the primary decision family is unchanged.",
        ],
    }
