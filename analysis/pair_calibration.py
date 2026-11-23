"""Simulate interval coverage and precision on the actual planned comparison graphs.

This is a structural sensitivity analysis with explicit synthetic variance
components. It does not replace calibration to a selected pilot's measurements.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import random

from exposurelab.design import Design, generate_units
from exposurelab.io import atomic_json, digest, file_digest, read_json, stable_seed
from exposurelab.pairs import comparison_tasks
from exposurelab.provenance import source_snapshot


def graph(design, runs, comparison):
    units = generate_units(design)
    kept = {unit.unit_id: unit for unit in units if unit.split == "test"}
    rows = []
    for run in range(runs):
        seen = set()
        for task in comparison_tasks(design, units, run, "test", degree=2):
            if task["comparison"] != comparison:
                continue
            a, b = task["unit_id"], task["other_unit_id"]
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            seen.add(key)
            doses = task["entity_doses"] if comparison == "entity" else task["fact_doses"]
            low, high = (a, b) if doses[0] < doses[1] else (b, a)
            rows.append({
                "run": run, "comparison": comparison, "relation": kept[a].relation,
                "unit_a": key[0], "unit_b": key[1], "low_unit": low, "high_unit": high,
            })
    strata = {uid: (unit.relation, unit.base_cell) for uid, unit in kept.items()}
    return rows, strata


def coefficients(edges, unit_strata, draws, seed):
    """Exact outcome-independent linear weights for the reference resampler."""
    import numpy as np
    uids = sorted(unit_strata)
    unit_index = {uid: i for i, uid in enumerate(uids)}
    strata = defaultdict(list)
    for uid in uids:
        strata[tuple(unit_strata[uid])].append(unit_index[uid])
    runs = sorted({row["run"] for row in edges})
    relations = sorted({row["relation"] for row in edges})
    run_index = {run: i for i, run in enumerate(runs)}
    groups = {}
    per_run = np.zeros((len(runs), len(edges)))
    for run in runs:
        for relation in relations:
            indices = np.array([i for i, row in enumerate(edges)
                                if row["run"] == run and row["relation"] == relation])
            if not len(indices):
                raise ValueError("Missing relation/run group.")
            groups[run, relation] = indices
            per_run[run_index[run], indices] = 1 / len(relations) / len(indices)
    left = np.array([unit_index[row["unit_a"]] for row in edges])
    right = np.array([unit_index[row["unit_b"]] for row in edges])
    samples, discarded = [], 0
    rng = random.Random(seed)
    while len(samples) < draws:
        weights = np.zeros(len(uids))
        for members in strata.values():
            np.add.at(weights, rng.choices(members, k=len(members)), 1)
        edge_weights = weights[left] * weights[right]
        if any(not edge_weights[indices].sum() for indices in groups.values()):
            discarded += 1
            if discarded > draws:
                raise ValueError("Graph too sparse for stable nonempty resampling.")
            continue
        sampled_runs = rng.choices(runs, k=len(runs))
        counts = {run: sampled_runs.count(run) for run in runs}
        vector = np.zeros(len(edges))
        for (run, _), indices in groups.items():
            vector[indices] = (edge_weights[indices] / edge_weights[indices].sum()
                               * counts[run] / len(runs) / len(relations))
        samples.append(vector)
    return np.array(samples), per_run, discarded, unit_index, run_index


def evaluate(values, weights, per_run, truth):
    import numpy as np
    from scipy.stats import t
    run_estimates = values @ per_run.T
    estimate = run_estimates.mean(axis=1)
    boot = values @ weights.T
    cross95 = np.quantile(boot, [.025, .975], axis=1).T
    cross90 = np.quantile(boot, [.05, .95], axis=1).T
    se = run_estimates.std(axis=1, ddof=1) / run_estimates.shape[1] ** .5
    t95 = t.ppf(.975, run_estimates.shape[1] - 1)
    t90 = t.ppf(.95, run_estimates.shape[1] - 1)
    run95 = np.stack([estimate - t95 * se, estimate + t95 * se], axis=1)
    run90 = np.stack([estimate - t90 * se, estimate + t90 * se], axis=1)
    envelope95 = np.stack([np.minimum(cross95[:, 0], run95[:, 0]),
                           np.maximum(cross95[:, 1], run95[:, 1])], axis=1)
    envelope90 = np.stack([np.minimum(cross90[:, 0], run90[:, 0]),
                           np.maximum(cross90[:, 1], run90[:, 1])], axis=1)
    output = {}
    for name, interval in (("crossed95", cross95), ("run_t95", run95),
                           ("envelope95", envelope95)):
        coverage = float(np.mean((interval[:, 0] <= truth) & (truth <= interval[:, 1])))
        output[name] = {
            "coverage": coverage,
            "coverage_monte_carlo_se": (coverage * (1 - coverage) / len(values)) ** .5,
            "mean_width": float(np.mean(interval[:, 1] - interval[:, 0])),
            "positive_over_chance_rate": float(np.mean(interval[:, 0] > .5)),
        }
    output["envelope90_equivalence_within_0.45_0.55_rate"] = float(np.mean(
        (envelope90[:, 0] > .45) & (envelope90[:, 1] < .55)))
    output["empirical_estimate_sd"] = float(estimate.std(ddof=1))
    output["estimate_bias"] = float(estimate.mean() - truth)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--bootstrap-draws", type=int, default=500)
    args = parser.parse_args()
    if args.output.exists() or min(args.simulations, args.bootstrap_draws) < 100:
        raise SystemExit("Use a fresh output directory and at least 100 replicates/draws.")
    import numpy as np
    args.output.mkdir(parents=True)
    snapshot = source_snapshot()
    scenarios = [
        {"name": "independent_edges", "node": 0., "run": 0., "edge": .10, "signed": False},
        {"name": "shared_nodes", "node": .10, "run": 0., "edge": .04, "signed": False},
        {"name": "shared_runs", "node": 0., "run": .10, "edge": .04, "signed": False},
        {"name": "nodes_and_runs", "node": .08, "run": .06, "edge": .04, "signed": False},
        {"name": "signed_node_preferences", "node": .10, "run": .06, "edge": .04, "signed": True},
    ]
    plan = {
        "status": "recorded_before_simulations", "simulations": args.simulations,
        "bootstrap_draws": args.bootstrap_draws, "scenarios": scenarios,
        "true_preferences": [.5, .55, .6], "comparisons": ["fact", "entity", "conflict"],
        "configurations": [{"config": "configs/pilot.json", "runs": 3},
                           {"config": "configs/confirmatory.json", "runs": 6}],
        "variance_model": "Independent zero-mean uniform node, run and edge components with "
                          "the recorded half-ranges. Node values are shared across edges/runs. "
                          "Signed scenarios subtract the low-dose node from the high-dose node.",
        "bootstrap": "The same prespecified resampling coefficients are reused across simulated "
                     "datasets; this matches the reference method's fixed bootstrap seed.",
        "scope": "Structural coverage/precision sensitivity, not empirical selected-pilot power.",
        "scientific_source": snapshot,
        "processor_sha256": file_digest(Path(__file__)),
        "reference_interval_source_sha256": file_digest(Path(__file__).with_name("pair_intervals.py")),
    }
    atomic_json(args.output / "plan.json", plan)
    results = []
    for config in plan["configurations"]:
        design = Design.from_dict(read_json(Path(config["config"])))
        for comparison in plan["comparisons"]:
            rows, strata = graph(design, config["runs"], comparison)
            seed = stable_seed("pair-coverage-20261026", design.name, comparison)
            weights, per_run, discarded, unit_index, run_index = coefficients(
                rows, strata, args.bootstrap_draws, seed)
            high = np.array([unit_index[row["high_unit"]] for row in rows])
            low = np.array([unit_index[row["low_unit"]] for row in rows])
            run_ids = np.array([run_index[row["run"]] for row in rows])
            rng = np.random.default_rng(seed)
            for scenario in scenarios:
                node = rng.uniform(-scenario["node"], scenario["node"],
                                   size=(args.simulations, len(unit_index)))
                run = rng.uniform(-scenario["run"], scenario["run"],
                                  size=(args.simulations, len(run_index)))
                error = rng.uniform(-scenario["edge"], scenario["edge"],
                                    size=(args.simulations, len(rows)))
                deviations = (node[:, high] + (-1 if scenario["signed"] else 1) * node[:, low]
                              + run[:, run_ids] + error)
                for truth in plan["true_preferences"]:
                    values = truth + deviations
                    if np.any((values < 0) | (values > 1)):
                        raise ValueError("Variance scenario left probability bounds; no silent clipping.")
                    results.append({
                        "design": design.name, "design_specification": asdict(design),
                        "runs": config["runs"], "comparison": comparison, "scenario": scenario,
                        "true_preference": truth, "edges": len(rows), "units": len(strata),
                        "graph_sha256": digest(rows), "discarded_bootstrap_draws": discarded,
                        **evaluate(values, weights, per_run, truth),
                    })
            atomic_json(args.output / "progress.json", {
                "status": "simulating", "completed_graph": [design.name, comparison],
                "completed_scenarios": len(results),
            })
            print(f"Completed {design.name}/{comparison}: {len(rows)} edges.", flush=True)
    atomic_json(args.output / "report.json", {
        "status": "structural_simulation_complete_not_full_precision_gate",
        "plan_sha256": file_digest(args.output / "plan.json"), "results": results,
        "remaining": [
            "Inspect coverage failures before choosing the main uncertainty method.",
            "Calibrate variance ranges to the acquisition-selected pilot.",
            "Simulate scalar contrasts and paired readout/report AUC differences, including fitting.",
            "Freeze multiplicity and equivalence rules before main-test inference.",
        ],
    })


if __name__ == "__main__":
    main()
