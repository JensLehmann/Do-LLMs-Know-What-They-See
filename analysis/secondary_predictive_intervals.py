"""Full-pipeline crossed refits for the frozen secondary predictive panel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import random
import time

from analysis.main_inference import IncompleteBootstrap, analysis_seed, summarize_bootstrap
from analysis.refit_auc import resample_weights
from analysis.secondary_refit_controls import refit_controls

FAMILIES = {
    "assertion_probe", "calibrated_verbal", "likelihood", "entity_cue_probe",
    "original_checkpoint_probe", "penultimate_position_probe", "lexical", "counts",
    "verbal_plus_likelihood", "shuffled_label_probe",
}
_CONTEXT = None
_THREAD_LIMITER = None


def predictive_metrics(report):
    """A fixed vector of AUCs and paired differences from one complete refit."""
    families = report["families"]
    if (set(families) != FAMILIES or report["model_fits"] != 390
            or len(report["relation_holdouts"]) != 8
            or set(report["training_size_sensitivity"]) != {"0.25", "0.5", "1.0"}):
        raise ValueError("The complete frozen secondary fit inventory is required.")
    values = {}
    for name, item in sorted(families.items()):
        values["auc/" + name] = item["test_auc"]
        if item["wording_transfer_test_auc"] is not None:
            values["transfer_auc/" + name] = item["wording_transfer_test_auc"]
        for entity, value in sorted(item.get("by_entity_dose", {}).items()):
            values[f"entity_{entity}_auc/{name}"] = value
    for baseline in ("calibrated_verbal", "likelihood", "verbal_plus_likelihood"):
        for scope in ("auc", "transfer_auc", "entity_64_auc", "entity_256_auc"):
            values[f"{scope}_gap/assertion_probe_minus_{baseline}"] = (
                values[f"{scope}/assertion_probe"] - values[f"{scope}/{baseline}"])
    for relation, item in sorted(report["relation_holdouts"].items()):
        values[f"relation_holdout_auc/{relation}"] = item["heldout_test_auc"]
        values[f"relation_holdout_transfer_auc/{relation}"] = item["heldout_wording_transfer_auc"]
    for fraction, item in sorted(report["training_size_sensitivity"].items()):
        values["training_fraction_auc/" + fraction] = item["selection"]["test_auc"]
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("A secondary predictive estimate is nonfinite.")
    return values


def selected_models(report):
    items = {"family/" + name: value for name, value in report["families"].items()}
    items.update({"relation/" + name: value["selection"]
                  for name, value in report["relation_holdouts"].items()})
    items.update({"training_fraction/" + name: value["selection"]
                  for name, value in report["training_size_sensitivity"].items()})
    return {key: (value["selected_variant"], value["C"]) for key, value in items.items()}


def _initialize(context):
    global _CONTEXT, _THREAD_LIMITER
    from threadpoolctl import threadpool_limits

    _CONTEXT = context
    _THREAD_LIMITER = threadpool_limits(limits=1)


def _fit_job(job):
    import numpy as np

    index, weights, runs = job
    context = _CONTEXT
    if weights is None:
        weights = np.ones(len(context["units"]), dtype=int)
    values, selections, reports, fits = {}, {}, {}, 0
    for run in sorted(runs):
        seconds = context["deadline"] - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("The secondary refit deadline was reached.")
        checkpoint = context["checkpoints"][run]
        report, _, _ = refit_controls(
            context["design"], context["units"], run, checkpoint["primary"], checkpoint["transfer"],
            checkpoint["assertions"], checkpoint["cues"], context["original"],
            context["layers"], unit_weights=weights, maximum_seconds=seconds)
        values[run] = predictive_metrics(report)
        selections[run] = selected_models(report)
        fits += report["model_fits"]
        if index < 0:
            reports[run] = report
    return index, values, selections, fits, reports


def full_secondary_refit_intervals(design, units, checkpoints, original, layers, *,
                                  draws=1000, workers=32, maximum_seconds=4 * 3600,
                                  start_method="fork", progress=None, expected_reference_reports=None):
    """Refit all ten methods, holdouts and sample sizes for every required draw.

    Unit weights are shared across checkpoints. Run multiplicities are sampled
    independently. All dimensions form one joint bootstrap vector, using the
    named secondary-refit seed; none changes the primary test family.
    Provenance verification and the production 3,072-unit/1,000-draw gate belong
    to the disk runner. Smaller fixtures are supported for method validation.
    """
    units = list(units)
    design.validate()
    if expected_reference_reports is not None and set(expected_reference_reports) != set(range(6)):
        raise ValueError("Reference parity requires all six previously verified point reports.")
    if (len(units) != design.units or len({unit.unit_id for unit in units}) != design.units
            or set(checkpoints) != set(range(6)) or any(type(run) is not int for run in checkpoints)
            or layers != [8, 16, 24, 32] or type(draws) is not int or draws < 2
            or type(workers) is not int or not 1 <= workers <= 32
            or maximum_seconds <= 0 or start_method not in {"fork", "spawn"}):
        raise ValueError("Invalid complete secondary refit frame or execution bound.")
    ids = [unit.unit_id for unit in units]
    splits = [unit.split for unit in units]
    for checkpoint in checkpoints.values():
        if (checkpoint["primary"]["unit_ids"] != ids
                or list(checkpoint["primary"]["splits"]) != splits):
            raise ValueError("Every checkpoint must use the same ordered unit frame.")
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    seed = analysis_seed("secondary_full_pipeline_refit")
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    plans = [resample_weights(ids, splits, strata, unit_rng, list(range(6)), run_rng)
             for _ in range(draws)]
    started = time.monotonic()
    context = {
        "design": design, "units": units, "checkpoints": checkpoints, "original": original,
        "layers": layers, "deadline": started + maximum_seconds,
    }
    executor = ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context(start_method),
        initializer=_initialize, initargs=(context,))
    points, reference_reports, selection_counts = {}, {}, {}
    samples, fits, metric_names = {}, 0, None
    try:
        jobs = [(-run - 1, None, [run]) for run in range(6)]
        for index, values, selections, count, reports in executor.map(_fit_job, jobs):
            run = -index - 1
            if set(values) != {run} or set(reports) != {run}:
                raise ValueError("Reference fit identity differs.")
            points[run], reference_reports[run] = values[run], reports[run]
            if expected_reference_reports is not None:
                expected_report = expected_reference_reports[run]
                for field in ("families", "relation_holdouts", "training_size_sensitivity",
                              "model_fits", "fit_seed", "readout_source_sha256"):
                    if reports[run][field] != expected_report.get(field):
                        raise ValueError(f"Reference parity failed before bootstrap: run {run}, {field}")
            selection_counts[run] = {name: Counter() for name in selections[run]}
            fits += count
            if metric_names is None:
                metric_names = set(values[run])
                samples = {name: [] for name in sorted(metric_names)}
            if set(values[run]) != metric_names:
                raise ValueError("Reference fits do not share the full metric inventory.")
            if progress:
                progress({"phase": "reference", "completed": len(points), "total": 6, "model_fits": fits})
        jobs = [(index, weights, sorted(counts)) for index, (weights, counts) in enumerate(plans)]
        for expected, result in enumerate(executor.map(_fit_job, jobs)):
            index, values, selections, count, _ = result
            if index != expected or set(values) != set(plans[index][1]):
                raise ValueError("Secondary bootstrap draw identity differs.")
            fits += count
            run_counts = plans[index][1]
            if any(set(value) != metric_names for value in values.values()):
                raise ValueError("A secondary refit omitted a required metric.")
            for name in samples:
                samples[name].append(math.fsum(
                    multiplicity * values[run][name] for run, multiplicity in run_counts.items()) / 6)
            for run, selected in selections.items():
                if set(selected) != set(selection_counts[run]):
                    raise ValueError("A refit omitted a required model-selection stage.")
                for name, choice in selected.items():
                    selection_counts[run][name][choice] += 1
            if progress:
                progress({"phase": "bootstrap", "completed": index + 1,
                          "total": draws, "model_fits": fits})
    except Exception as error:
        raise IncompleteBootstrap(
            f"Full secondary refits are incomplete; no replacement or successful-draw subset: {error}"
        ) from error
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    summaries = {
        name: summarize_bootstrap(
            "secondary_predictive/" + name, {run: points[run][name] for run in range(6)},
            values, draws=draws, unit_count=len(units), seed=seed)
        for name, values in samples.items()}
    return {
        "status": "complete_secondary_predictive_refit_vector",
        "results": summaries, "reference_reports": reference_reports,
        "selection_counts": {
            run: {name: [{"variant": variant, "C": c, "draws": count}
                         for (variant, c), count in sorted(counts.items())]
                  for name, counts in selections.items()}
            for run, selections in selection_counts.items()},
        "draws": draws, "seed": seed, "runs": 6, "unit_bundles": len(units),
        "metrics": len(summaries), "model_fits": fits, "workers": workers,
        "seconds": time.monotonic() - started, "discarded_draws": 0,
        "independent_original_checkpoints": 1,
        "limitations": [
            "All secondary metrics share one joint resampling vector and named seed.",
            "The frozen six-run approximation retains its documented coverage limitations.",
            "Original-checkpoint assignment views are not independent model replications.",
            "Shuffled labels are a fixed diagnostic, not an exact randomization test.",
            "These intervals do not replace the primary decision family.",
        ],
    }
