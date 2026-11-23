"""Nonzero-effect calibration for the complete selected-readout pipeline.

The reference estimand averages analytically computed population AUCs of fitted
linear classifiers over independent simulated training datasets and runs.
Its Monte Carlo uncertainty is reported separately; oracle-feature AUC is never
substituted for the performance of the fitted, validation-selected pipeline.
"""

import math
import statistics

from analysis.refit_auc import fit_selected_readout, paired_refit_intervals
from analysis.refit_auc_calibration import holm_rejections
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.io import stable_seed


def gaussian_linear_auc(estimator, mean_difference, marginal_variance=1.0):
    """Exact population AUC for two Gaussians with common spherical covariance."""
    import numpy as np
    from scipy.special import ndtr

    delta = np.asarray(mean_difference, dtype=float)
    scale = estimator.named_steps["standardscaler"].scale_
    logistic = estimator.named_steps["logisticregression"]
    if (logistic.coef_.shape != (1, len(delta)) or delta.ndim != 1
            or not np.isfinite(delta).all() or marginal_variance <= 0
            or not math.isfinite(marginal_variance)
            or list(logistic.classes_) != [0, 1]):
        raise ValueError("Expected a binary linear model and a valid Gaussian population.")
    direction = logistic.coef_[0] / scale
    norm = float(np.linalg.norm(direction))
    if not norm:
        return .5
    return float(ndtr(float(direction @ delta) /
                      (math.sqrt(2 * marginal_variance) * norm)))


def simulate_panels(policy, scenario, seed):
    """Gaussian feature populations with shared unit effects across runs/views."""
    import numpy as np

    geometry = policy["method_geometry"]
    if (set(geometry) != set(policy["methods"])
            or set(scenario["signals"]) != set(geometry)
            or scenario["run_scale"] < 0):
        raise ValueError("Every method needs an explicit signal and geometry.")
    for name, spec in geometry.items():
        if (not isinstance(spec["dimensions"], int) or spec["dimensions"] < 1
                or not isinstance(spec["variants"], int) or spec["variants"] < 1
                or not math.isfinite(scenario["signals"][name])):
            raise ValueError("Invalid feature dimensions, view count or signal.")
    design = Design.from_dict(policy["design"])
    replicates = policy.get("training_replicates", 1)
    if (not isinstance(replicates, int) or isinstance(replicates, bool)
            or not 1 <= replicates <= 4):
        raise ValueError("Expected one to four complete counterbalancing cycles.")
    units = generate_units(design)
    ids = [unit.unit_id for unit in units]
    splits = np.asarray([unit.split for unit in units])
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    rng = np.random.default_rng(seed)
    width = max(spec["dimensions"] for spec in geometry.values())
    common_unit = rng.normal(size=(len(units), width))
    method_units = {
        name: [rng.normal(size=(len(units), spec["dimensions"]))
               for _ in range(spec["variants"])]
        for name, spec in geometry.items()
    }
    panels, populations = {}, {}
    for run in range(design.runs * replicates):
        # A new training seed repeats an assignment stream, not its realization
        # of model/run noise. Entity effects remain shared across all runs.
        assignment = run % design.runs
        doses = [assigned_cell(design, unit, assignment)[1] for unit in units]
        labels = np.asarray([int(dose == design.fact_doses[-1]) for dose in doses])
        shared_row = rng.normal(size=(len(units), width))
        methods, population = {}, {}
        for name, spec in geometry.items():
            dimensions = spec["dimensions"]
            shift = float(rng.normal(0, scenario["run_scale"]))
            signal = scenario["signals"][name] + shift
            delta = np.zeros(dimensions)
            delta[0] = signal
            views = []
            for index, unit_component in enumerate(method_units[name]):
                features = (math.sqrt(.30) * common_unit[:, :dimensions]
                            + math.sqrt(.25) * unit_component
                            + math.sqrt(.25) * shared_row[:, :dimensions]
                            + math.sqrt(.20) * rng.normal(size=unit_component.shape))
                features[:, 0] += (labels - .5) * signal
                views.append((f"view-{index:02d}", features))
            methods[name] = views
            # The four independent Gaussian components sum to unit variance.
            # Correlation across runs/methods/views does not change this marginal.
            population[name] = {"mean_difference": delta, "variance": 1.0}
        panels[run] = {"unit_ids": ids, "splits": splits, "labels": labels,
                       "usable": np.asarray([dose != 0 for dose in doses]), "methods": methods}
        populations[run] = population
    return panels, strata, populations


def reference_replicate(policy, scenario, iteration):
    """One independent draw of fitted-pipeline population AUC, without bootstrap."""
    import numpy as np

    seed = stable_seed(policy["seed_namespace"], "reference", scenario["name"], iteration) % 2**32
    panels, _, populations = simulate_panels(policy, scenario, seed)
    values, fits = {}, 0
    for run, panel in panels.items():
        values[run] = {}
        for name, variants in panel["methods"].items():
            report, _, estimator = fit_selected_readout(
                variants, panel["labels"], panel["splits"], panel["usable"],
                np.ones(len(panel["unit_ids"]), dtype=int),
                regularization=tuple(policy["regularization"]), seed=seed, return_estimator=True)
            population = populations[run][name]
            values[run][name] = gaussian_linear_auc(
                estimator, population["mean_difference"], population["variance"])
            fits += len(report["selection_candidates"])
    return {
        "scenario": scenario["name"], "iteration": iteration, "seed": seed,
        "population_auc": {name: statistics.mean(row[name] for row in values.values())
                           for name in policy["methods"]},
        "population_gaps": [statistics.mean(row[left] - row[right] for row in values.values())
                            for left, right in policy["comparisons"]],
        "model_fits": fits,
    }


def power_replicate(policy, scenario, iteration):
    from scipy.stats import t

    seed = stable_seed(policy["seed_namespace"], "power", scenario["name"], iteration) % 2**32
    bootstrap_seed = stable_seed(
        policy["seed_namespace"], "bootstrap", scenario["name"], iteration) % 2**32
    panels, strata, _ = simulate_panels(policy, scenario, seed)
    result = paired_refit_intervals(
        panels, strata, [tuple(pair) for pair in policy["comparisons"]],
        draws=policy["bootstrap_draws"], seed=bootstrap_seed,
        regularization=tuple(policy["regularization"]), maximum_seconds=policy["maximum_case_seconds"])
    rows = []
    for row in result["results"]:
        se = row["candidate_corrected_standard_error"]
        p = (float(t.sf((row["estimate"] - policy["meaningful_gap"]) / se, result["runs"] - 1))
             if se else 0. if row["estimate"] > policy["meaningful_gap"] else 1.)
        rows.append({
            "left": row["left"], "right": row["right"], "estimate": row["estimate"],
            "percentile_95": row["crossed_refit_percentile_95"],
            "centered_t_95": row["candidate_centered_t_95"],
            "meaningful_gap_p": p,
        })
    p_values = [row["meaningful_gap_p"] for row in rows]
    return {
        "scenario": scenario["name"], "iteration": iteration,
        "data_seed": seed, "bootstrap_seed": bootstrap_seed, "comparisons": rows,
        "holm_h2_rejections": holm_rejections(p_values, policy["alpha"]),
        "bonferroni_planning_rejections": [
            p <= policy["alpha"] / policy["planning_family_size"] for p in p_values],
        "model_fits": result["model_fits"], "elapsed_seconds": result["elapsed_seconds"],
    }


def summarize(reference_rows, power_rows, policy):
    """Retain finite-reference uncertainty when evaluating interval coverage."""
    from scipy.stats import t

    output = {}
    for scenario in policy["scenarios"]:
        name = scenario["name"]
        references = sorted((row for row in reference_rows if row["scenario"] == name),
                            key=lambda row: row["iteration"])
        powers = sorted((row for row in power_rows if row["scenario"] == name),
                        key=lambda row: row["iteration"])
        if ([r["iteration"] for r in references] != list(range(policy["reference_simulations"]))
                or [r["iteration"] for r in powers] != list(range(policy["power_simulations"]))):
            raise ValueError("Summaries require every prespecified independent simulation.")
        summaries = []
        for i, (left, right) in enumerate(policy["comparisons"]):
            gaps = [row["population_gaps"][i] for row in references]
            center = statistics.mean(gaps)
            se = statistics.stdev(gaps) / math.sqrt(len(gaps))
            half = float(t.ppf(.975, len(gaps) - 1)) * se
            reference_interval = [center - half, center + half]
            intervals = {}
            for method in ("percentile_95", "centered_t_95"):
                bounds = [row["comparisons"][i][method] for row in powers]
                intervals[method] = {
                    "coverage_of_reference_mean": sum(a <= center <= b for a, b in bounds) / len(bounds),
                    "definitely_cover_reference_interval": sum(
                        a <= reference_interval[0] and b >= reference_interval[1]
                        for a, b in bounds) / len(bounds),
                    "possibly_cover_reference_interval": sum(
                        a <= reference_interval[1] and b >= reference_interval[0]
                        for a, b in bounds) / len(bounds),
                    "mean_width": statistics.mean(b - a for a, b in bounds),
                }
            summaries.append({
                "left": left, "right": right, "reference_mean_gap": center,
                "reference_mcse": se, "reference_mc95": reference_interval,
                "reference_precision_sufficient": half <= policy["maximum_reference_mc_half_width"],
                "reference_mean_auc": {
                    method: statistics.mean(row["population_auc"][method] for row in references)
                    for method in (left, right)},
                "mean_estimate": statistics.mean(row["comparisons"][i]["estimate"] for row in powers),
                "intervals": intervals,
                "holm_h2_rejection_rate": statistics.mean(row["holm_h2_rejections"][i] for row in powers),
                "bonferroni_planning_rejection_rate": statistics.mean(
                    row["bonferroni_planning_rejections"][i] for row in powers),
            })
        output[name] = {
            "reference_simulations": len(references), "power_simulations": len(powers),
            "comparisons": summaries,
            "holm_h2_both_rejection_rate": statistics.mean(all(row["holm_h2_rejections"]) for row in powers),
            "bonferroni_planning_both_rejection_rate": statistics.mean(
                all(row["bonferroni_planning_rejections"]) for row in powers),
            "total_model_fits": sum(row["model_fits"] for row in references + powers),
            "limitation": "Power is interpreted only when the reference population gap exceeds "
                          "the meaningful margin. Monte Carlo coverage is uncertain; the "
                          "reference interval bounds show sensitivity to its finite precision.",
        }
    return output
