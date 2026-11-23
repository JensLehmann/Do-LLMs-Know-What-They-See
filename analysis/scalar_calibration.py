"""Coverage and power sensitivity for the planned scalar factorial contrasts."""

import argparse
from collections import defaultdict
from pathlib import Path
import random

from analysis.crossed_intervals import factorial_coefficients
from analysis.pair_calibration_v2 import intervals
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.io import atomic_json, digest, file_digest, read_json, stable_seed
from exposurelab.provenance import source_snapshot


def observations(design, runs):
    """Repeat the same six-assignment schedule for the 12-run sensitivity case."""
    units = [unit for unit in generate_units(design) if unit.split == "test"]
    return [{
        "run": run, "unit_id": unit.unit_id, "stratum": (unit.relation, unit.base_cell),
        "cell": assigned_cell(design, unit, run % 6),
    } for run in range(runs) for unit in units]


def linear_weights(rows, contrast, draws, seed):
    """Exact outcome-independent weights of the existing scalar bootstrap."""
    import numpy as np

    units = sorted({row["unit_id"] for row in rows})
    unit_index = {uid: i for i, uid in enumerate(units)}
    strata = defaultdict(list)
    mapping = {row["unit_id"]: tuple(row["stratum"]) for row in rows}
    for uid in units:
        strata[mapping[uid]].append(unit_index[uid])
    runs = sorted({row["run"] for row in rows})
    run_index = {run: i for i, run in enumerate(runs)}
    groups = {}
    per_run = np.zeros((len(runs), len(rows)))
    for run in runs:
        for cell, coefficient in contrast.items():
            indices = np.array([i for i, row in enumerate(rows)
                                if row["run"] == run and tuple(row["cell"]) == cell])
            if not len(indices):
                raise ValueError("Missing contrast cell.")
            groups[run, cell] = indices
            per_run[run_index[run], indices] = coefficient / len(indices)
    row_unit = np.array([unit_index[row["unit_id"]] for row in rows])
    rng, samples = random.Random(seed), []
    for _ in range(draws):
        weights = np.zeros(len(units))
        for ids in strata.values():
            np.add.at(weights, rng.choices(ids, k=len(ids)), 1)
        row_weights = weights[row_unit]
        selected_runs = rng.choices(runs, k=len(runs))
        counts = {run: selected_runs.count(run) for run in runs}
        vector = np.zeros(len(rows))
        for (run, cell), indices in groups.items():
            denominator = row_weights[indices].sum()
            if denominator <= 0:
                raise ValueError("A resampled exposure cell is empty.")
            vector[indices] = contrast[cell] * row_weights[indices] / denominator * counts[run] / len(runs)
        samples.append(vector)
    return np.array(samples), per_run, unit_index, run_index


def effect_code(cell, design, contrast_name):
    m, f = cell
    entity = -.5 if m == design.entity_doses[0] else .5
    fact = {design.fact_doses[0]: 0., design.fact_doses[1]: -.5,
            design.fact_doses[2]: .5}[f]
    return entity if contrast_name == "entity" else fact if contrast_name == "fact" else entity * fact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument("--bootstrap-draws", type=int, default=500)
    args = parser.parse_args()
    if args.output.exists() or min(args.simulations, args.bootstrap_draws) < 100:
        raise SystemExit("Use fresh output and at least 100 simulation/bootstrap replicates.")
    import numpy as np

    scenarios = [
        {"name": "independent_noise", "unit_intercept": 0., "unit_slope": 0.,
         "run_slope": 0., "noise": .10, "run_distribution": "uniform"},
        {"name": "shared_unit_intercepts", "unit_intercept": .15, "unit_slope": 0.,
         "run_slope": 0., "noise": .04, "run_distribution": "uniform"},
        {"name": "shared_unit_slopes", "unit_intercept": .08, "unit_slope": .20,
         "run_slope": 0., "noise": .04, "run_distribution": "uniform"},
        {"name": "shared_run_slopes", "unit_intercept": 0., "unit_slope": 0.,
         "run_slope": .10, "noise": .04, "run_distribution": "uniform"},
        {"name": "unit_and_run_slopes", "unit_intercept": .08, "unit_slope": .16,
         "run_slope": .06, "noise": .04, "run_distribution": "uniform"},
        {"name": "rare_skewed_run_slopes", "unit_intercept": .03, "unit_slope": .06,
         "run_slope": None, "noise": .02, "run_distribution": "rare_skew"},
    ]
    plan = {
        "status": "recorded_before_scalar_simulations",
        "simulations": args.simulations, "bootstrap_draws": args.bootstrap_draws,
        "runs": [6, 12], "contrasts": ["entity", "fact", "interaction"],
        "true_contrasts": [0., .05, .10], "scenarios": scenarios,
        "variance_model": "Outcome = .5 + unit_intercept + "
                          "(true_contrast + unit_slope + run_slope) * effect_code + row_noise. "
                          "Uniform parameters give half-ranges; all components have mean zero. "
                          "Rare skew takes .27 with probability .1 and -.03 otherwise. "
                          "Cell coding produces exactly the named population contrast.",
        "estimand": "Equal-cell factorial contrasts on the held-out unit panel, with shared "
                    "unit weights and independent run resampling.",
        "scope": "Structural sensitivity; not empirically calibrated power or main-method selection. "
                 "Twelve-run cases repeat the six assignment graphs; no training is launched.",
        "equivalence_margin": .05, "practically_meaningful_contrast": .05,
        "multiplicity": "Unadjusted diagnostic intervals; final primary-family correction pending.",
        "source": source_snapshot(), "processor_sha256": file_digest(Path(__file__)),
        "interval_source_sha256": file_digest(Path(__file__).with_name("pair_calibration_v2.py")),
        "reference_source_sha256": file_digest(Path(__file__).with_name("crossed_intervals.py")),
    }
    args.output.mkdir(parents=True)
    atomic_json(args.output / "plan.json", plan)
    design = Design.from_dict(read_json(Path("configs/confirmatory.json")))
    results = []
    for runs in plan["runs"]:
        rows = observations(design, runs)
        for name in plan["contrasts"]:
            seed = stable_seed("scalar-interval-v1-20261026", runs, name)
            contrast = factorial_coefficients(design.entity_doses, design.fact_doses)[name]
            weights, per_run, units, run_ids = linear_weights(rows, contrast, args.bootstrap_draws, seed)
            unit_index = np.array([units[row["unit_id"]] for row in rows])
            run_index = np.array([run_ids[row["run"]] for row in rows])
            code = np.array([effect_code(row["cell"], design, name) for row in rows])
            if not np.allclose(per_run @ code, 1):
                raise ValueError("Effect coding does not recover the intended contrast.")
            for scenario in scenarios:
                rng = np.random.default_rng(stable_seed(seed, scenario["name"]))
                u0 = rng.uniform(-scenario["unit_intercept"], scenario["unit_intercept"],
                                 (args.simulations, len(units)))
                u1 = rng.uniform(-scenario["unit_slope"], scenario["unit_slope"],
                                 (args.simulations, len(units)))
                r1 = (np.where(rng.random((args.simulations, runs)) < .1, .27, -.03)
                      if scenario["run_distribution"] == "rare_skew"
                      else rng.uniform(-scenario["run_slope"], scenario["run_slope"],
                                       (args.simulations, runs)))
                noise = rng.uniform(-scenario["noise"], scenario["noise"],
                                    (args.simulations, len(rows)))
                base = .5 + u0[:, unit_index] + (u1[:, unit_index] + r1[:, run_index]) * code + noise
                # Unit weights preserve every exposure-cell total, so the
                # fixed effect shifts every bootstrap draw by the same amount.
                if not np.allclose(weights @ code, 1):
                    raise ValueError("Resampled effect coding changed the fixed contrast.")
                point, bounds = intervals(base, weights, per_run)
                for truth in plan["true_contrasts"]:
                    values = base + truth * code
                    if values.min() < 0 or values.max() > 1:
                        raise ValueError("Outcome outside probability range; no clipping.")
                    methods = {}
                    for method in ("percentile", "run_t", "envelope", "corrected_bootstrap_t"):
                        interval = bounds[f"{method}_95"]
                        eq = bounds[f"{method}_90"] + truth
                        coverage = float(np.mean((interval[:, 0] <= 0) & (interval[:, 1] >= 0)))
                        methods[method] = {
                            "coverage95": coverage,
                            "coverage_monte_carlo_se": (coverage * (1 - coverage) / args.simulations) ** .5,
                            "mean_width95": float(np.mean(interval[:, 1] - interval[:, 0])),
                            "positive_effect_rate": float(np.mean(interval[:, 0] + truth > 0)),
                            "lower95_exceeds_practical_0.05_rate": float(np.mean(interval[:, 0] + truth > .05)),
                            "equivalence_within_minus0.05_plus0.05_rate": float(np.mean(
                                (eq[:, 0] > -.05) & (eq[:, 1] < .05))),
                        }
                    results.append({
                        "runs": runs, "contrast": name, "true_contrast": truth,
                        "scenario": scenario, "units": len(units), "rows": len(rows),
                        "assignment_sha256": digest(rows), "methods": methods,
                        "estimate_bias": float(point.mean()),
                        "empirical_estimate_sd": float(point.std(ddof=1)),
                    })
            atomic_json(args.output / "progress.json",
                        {"completed": [runs, name], "cases": len(results)})
            print(f"Completed scalar {name} / {runs} runs.", flush=True)
    atomic_json(args.output / "report.json", {
        "status": "scalar_structural_sensitivity_complete_not_full_power_gate",
        "plan_sha256": file_digest(args.output / "plan.json"), "results": results,
    })


if __name__ == "__main__":
    main()
