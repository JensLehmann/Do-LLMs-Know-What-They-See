"""Prospective sensitivity check of a finite-run correction, not a chosen estimator."""

import argparse
from pathlib import Path

from analysis.pair_calibration import coefficients, graph
from exposurelab.design import Design
from exposurelab.io import atomic_json, digest, file_digest, read_json, stable_seed
from exposurelab.provenance import source_snapshot


def intervals(values, weights, per_run):
    """Return candidate intervals without using the simulated true effect."""
    import numpy as np
    from scipy.stats import t

    runs = per_run.shape[0]
    if runs < 3:
        raise ValueError("At least three independent runs are required.")
    run_means = values @ per_run.T
    point = run_means.mean(axis=1)
    boot = values @ weights.T
    run_se = run_means.std(axis=1, ddof=1) / runs ** .5
    # Finite R correction compensates for the empirical run distribution's
    # (R-1)/R variance. Applied to the whole bootstrap variance, it is a
    # conservative candidate when much of the uncertainty comes from units.
    corrected_se = boot.std(axis=1, ddof=1) * (runs / (runs - 1)) ** .5
    result = {}
    for level in (.90, .95):
        alpha = (1 - level) / 2
        critical = t.ppf(1 - alpha, runs - 1)
        cross = np.quantile(boot, [alpha, 1 - alpha], axis=1).T
        run_t = np.stack([point - critical * run_se, point + critical * run_se], axis=1)
        corrected = np.stack([point - critical * corrected_se,
                              point + critical * corrected_se], axis=1)
        envelope = np.stack([np.minimum(cross[:, 0], run_t[:, 0]),
                             np.maximum(cross[:, 1], run_t[:, 1])], axis=1)
        for name, interval in (("percentile", cross), ("run_t", run_t),
                               ("envelope", envelope), ("corrected_bootstrap_t", corrected)):
            result[f"{name}_{round(level * 100)}"] = interval
    return point, result


def simulate(design, runs, comparison, simulations, draws, scenarios, true_preferences):
    import numpy as np

    # Each six-run cycle covers all six assignments. Repeating this fixed
    # comparison graph models extra independent training seeds, without
    # changing the scientific design or launching any additional training.
    cycle, strata = graph(design, 6, comparison)
    if runs % 6:
        raise ValueError("Use complete six-assignment cycles.")
    rows = [{**row, "run": row["run"] + offset}
            for offset in range(0, runs, 6) for row in cycle]
    seed = stable_seed("pair-interval-validation-v2-20261026", runs, comparison)
    weights, per_run, discarded, uids, run_ids = coefficients(rows, strata, draws, seed)
    high = np.array([uids[row["high_unit"]] for row in rows])
    low = np.array([uids[row["low_unit"]] for row in rows])
    run_index = np.array([run_ids[row["run"]] for row in rows])
    results = []
    for scenario in scenarios:
        rng = np.random.default_rng(stable_seed(seed, scenario["name"]))
        node = rng.uniform(-scenario["node"], scenario["node"], (simulations, len(uids)))
        if scenario["run_distribution"] == "rare_skew":
            # Mean exactly zero: .1 * .27 + .9 * (-.03) = 0.
            run = np.where(rng.random((simulations, runs)) < .1, .27, -.03)
        elif scenario["run_distribution"] == "symmetric_mixture":
            scale = np.where(rng.random((simulations, runs)) < .1, .24, .03)
            run = rng.uniform(-1, 1, (simulations, runs)) * scale
        else:
            run = rng.uniform(-scenario["run"], scenario["run"], (simulations, runs))
        edge = rng.uniform(-scenario["edge"], scenario["edge"], (simulations, len(rows)))
        deviations = node[:, high] + (-1 if scenario["signed"] else 1) * node[:, low]
        deviations += run[:, run_index] + edge
        if min(true_preferences) + deviations.min() < 0 or max(true_preferences) + deviations.max() > 1:
            raise ValueError("Invalid probability scenario; do not clip simulated outcomes.")
        # All candidate methods are translation-equivariant. Reuse deviations
        # and intervals across truths instead of repeating matrix products.
        point, bounds = intervals(deviations, weights, per_run)
        for truth in true_preferences:
            methods = {}
            for name in ("percentile", "run_t", "envelope", "corrected_bootstrap_t"):
                interval = bounds[f"{name}_95"]
                cover = float(np.mean((interval[:, 0] <= 0) & (interval[:, 1] >= 0)))
                eq = bounds[f"{name}_90"] + truth
                methods[name] = {
                    "coverage95": cover,
                    "coverage_monte_carlo_se": (cover * (1 - cover) / simulations) ** .5,
                    "mean_width95": float(np.mean(interval[:, 1] - interval[:, 0])),
                    "positive_over_chance_rate": float(np.mean(interval[:, 0] + truth > .5)),
                    "equivalence_within_0.45_0.55_rate": float(np.mean(
                        (eq[:, 0] > .45) & (eq[:, 1] < .55))),
                }
            results.append({
                "runs": runs, "comparison": comparison, "scenario": scenario,
                "true_preference": truth, "edges": len(rows), "units": len(strata),
                "graph_sha256": digest(rows), "discarded_bootstrap_draws": discarded,
                "methods": methods, "estimate_bias": float(point.mean()),
                "empirical_estimate_sd": float(point.std(ddof=1)),
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument("--bootstrap-draws", type=int, default=500)
    args = parser.parse_args()
    if args.output.exists() or args.simulations < 100 or args.bootstrap_draws < 100:
        raise SystemExit("Use fresh output and at least 100 replicates and bootstrap draws.")
    scenarios = [
        {"name": "independent_edges", "node": 0., "run": 0., "edge": .10, "signed": False,
         "run_distribution": "uniform"},
        {"name": "shared_nodes", "node": .10, "run": 0., "edge": .04, "signed": False,
         "run_distribution": "uniform"},
        {"name": "shared_runs", "node": 0., "run": .10, "edge": .04, "signed": False,
         "run_distribution": "uniform"},
        {"name": "nodes_and_runs", "node": .08, "run": .06, "edge": .04, "signed": False,
         "run_distribution": "uniform"},
        {"name": "signed_node_preferences", "node": .10, "run": .06, "edge": .04, "signed": True,
         "run_distribution": "uniform"},
        {"name": "symmetric_run_mixture", "node": .03, "run": None, "edge": .02, "signed": False,
         "run_distribution": "symmetric_mixture"},
        {"name": "rare_skewed_runs", "node": .03, "run": None, "edge": .02, "signed": False,
         "run_distribution": "rare_skew"},
    ]
    args.output.mkdir(parents=True)
    plan = {
        "status": "recorded_before_simulation_outcomes",
        "simulations": args.simulations, "bootstrap_draws": args.bootstrap_draws,
        "runs": [6, 12], "comparisons": ["fact", "entity", "conflict"],
        "true_preferences": [.5, .55, .6], "scenarios": scenarios,
        "config": "configs/confirmatory.json",
        "candidate_method": "Centered t(R-1) interval with bootstrap SD multiplied by "
                            "sqrt(R/(R-1)). The full variance receives the correction.",
        "variance_model": "Independent zero-mean bounded node, run and edge components; "
                          "node values shared across runs/edges. Uniform entries are half-ranges. "
                          "Symmetric mixture: 10% Uniform[-.24,.24], otherwise Uniform[-.03,.03]. "
                          "Rare skew: .27 with probability .1, otherwise -.03.",
        "twelve_run_scope": "Sensitivity only; repeat the six fixed assignment/edge graphs "
                            "with new run effects. No additional training is selected or launched.",
        "criteria": "Report all coverage/width/power results. A correction is not validated by "
                    "one favorable scenario. Do not choose a method or main run count here.",
        "limitations": [
            "Simulation uses collapsed edge probabilities, not fitted model readouts.",
            "Rare skew is a deliberate finite-run stress case, not an estimate of observed prevalence.",
            "Noise components must still be calibrated to an acquisition-selected pilot.",
            "Coverage findings do not establish arbitrary-distribution guarantees.",
        ],
        "source": source_snapshot(),
        "processor_sha256": file_digest(Path(__file__)),
        "coefficient_source_sha256": file_digest(Path(__file__).with_name("pair_calibration.py")),
    }
    atomic_json(args.output / "plan.json", plan)
    design = Design.from_dict(read_json(Path(plan["config"])))
    results = []
    for runs in plan["runs"]:
        for comparison in plan["comparisons"]:
            results.extend(simulate(design, runs, comparison, args.simulations, args.bootstrap_draws,
                                    scenarios, plan["true_preferences"]))
            atomic_json(args.output / "progress.json", {
                "completed_graph": [runs, comparison], "completed_cases": len(results),
            })
            print(f"Completed {runs} runs / {comparison}.", flush=True)
    atomic_json(args.output / "report.json", {
        "status": "candidate_method_sensitivity_complete_not_main_method_selection",
        "plan_sha256": file_digest(args.output / "plan.json"), "results": results,
    })


if __name__ == "__main__":
    main()
