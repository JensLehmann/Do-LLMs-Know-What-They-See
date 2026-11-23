"""Structural null calibration for refitted, selected readout AUC differences."""

import argparse
from datetime import datetime, timezone
import math
import multiprocessing
import os
from pathlib import Path
import statistics
import time

from analysis.refit_auc import paired_refit_intervals
from exposurelab.design import Design, assigned_cell, generate_units
from exposurelab.io import atomic_json, file_digest, read_json, stable_seed


def holm_rejections(p_values, alpha=.05):
    if not p_values or not 0 < alpha < 1 or any(
            not math.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise ValueError("Holm correction requires valid probabilities and a testing level.")
    rejected = [False] * len(p_values)
    for order, index in enumerate(sorted(range(len(p_values)), key=lambda i: (p_values[i], i))):
        if p_values[index] > alpha / (len(p_values) - order):
            break
        rejected[index] = True
    return rejected


def simulate_panels(policy, scenario, seed):
    """Exchangeable methods give exactly zero expected learned-pipeline gaps."""
    if "method_geometry" in policy:
        return simulate_zero_signal_geometry(policy, scenario, seed)
    import numpy as np
    design = Design.from_dict(policy["design"])
    units = generate_units(design)
    ids = [unit.unit_id for unit in units]
    splits = np.asarray([unit.split for unit in units])
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    rng = np.random.default_rng(seed)
    shape = len(units), policy["features"]
    common_unit = rng.normal(size=shape)
    method_unit = {method: rng.normal(size=shape) for method in policy["methods"]}
    panels = {}
    for run in range(design.runs):
        doses = [assigned_cell(design, unit, run)[1] for unit in units]
        labels = np.asarray([int(dose == design.fact_doses[-1]) for dose in doses])
        usable = np.asarray([dose != 0 for dose in doses])
        row_common = rng.normal(size=shape)
        methods = {}
        for method in policy["methods"]:
            x = (math.sqrt(.35) * common_unit + math.sqrt(.25) * method_unit[method]
                 + math.sqrt(.20) * row_common + math.sqrt(.20) * rng.normal(size=shape))
            if scenario["run_distribution"] == "none":
                run_shift = 0.
            elif scenario["run_distribution"] == "normal":
                run_shift = scenario["run_scale"] * rng.normal()
            elif scenario["run_distribution"] == "rare_skew":
                run_shift = .9 if rng.random() < .1 else -.1
            else:
                raise ValueError("Unknown simulated run distribution.")
            x[:, 0] += (labels - .5) * (scenario["signal"] + run_shift)
            methods[method] = [("all_features", x), ("first_half", x[:, :shape[1] // 2])]
        panels[run] = {
            "unit_ids": ids, "splits": splits, "labels": labels, "usable": usable,
            "methods": methods,
        }
    return panels, strata


def simulate_zero_signal_geometry(policy, scenario, seed):
    """Unequal dimensions/search sizes under a class-independent exact null.

    Training and validation may overfit noise, but independent population test
    features contain no label information. Every fitted pipeline consequently
    has population AUC 0.5, even with unequal model-selection complexity.
    """
    import numpy as np
    geometry = policy["method_geometry"]
    if (set(geometry) != set(policy["methods"]) or scenario["signal"] != 0
            or scenario["run_distribution"] not in ("none", "lognormal_noise")
            or scenario["run_scale"] < 0):
        raise ValueError("Unequal-geometry calibration requires a class-independent null.")
    for value in geometry.values():
        if (set(value) != {"dimensions", "variants"}
                or not isinstance(value["dimensions"], int) or value["dimensions"] < 1
                or not isinstance(value["variants"], int) or value["variants"] < 1):
            raise ValueError("Positive feature and variant counts are required.")
    design = Design.from_dict(policy["design"])
    units = generate_units(design)
    ids = [unit.unit_id for unit in units]
    splits = np.asarray([unit.split for unit in units])
    strata = {unit.unit_id: (unit.relation, unit.base_cell) for unit in units}
    rng = np.random.default_rng(seed)
    width = max(value["dimensions"] for value in geometry.values())
    common_unit = rng.normal(size=(len(units), width))
    method_units = {
        name: [rng.normal(size=(len(units), geometry[name]["dimensions"]))
               for _ in range(geometry[name]["variants"])]
        for name in policy["methods"]
    }
    panels = {}
    for run in range(design.runs):
        # Feature generation does not consume labels, doses, split membership or
        # the design seed. Unit effects remain shared across the six runs.
        common_row = rng.normal(size=(len(units), width))
        methods = {}
        for name in policy["methods"]:
            dimensions = geometry[name]["dimensions"]
            noise_scale = (float(rng.lognormal(0, scenario["run_scale"]))
                           if scenario["run_distribution"] == "lognormal_noise" else 1.)
            methods[name] = [
                (f"view-{index:02d}",
                 math.sqrt(.30) * common_unit[:, :dimensions]
                 + math.sqrt(.25) * unit_component
                 + math.sqrt(.25) * common_row[:, :dimensions]
                 + math.sqrt(.20) * noise_scale * rng.normal(size=unit_component.shape))
                for index, unit_component in enumerate(method_units[name])
            ]
        doses = [assigned_cell(design, unit, run)[1] for unit in units]
        panels[run] = {
            "unit_ids": ids, "splits": splits,
            "labels": np.asarray([int(dose == design.fact_doses[-1]) for dose in doses]),
            "usable": np.asarray([dose != 0 for dose in doses]),
            "methods": methods,
        }
    return panels, strata


def one_simulation(policy, scenario, iteration):
    from scipy.stats import t
    seed = stable_seed(policy["seed_namespace"], "data", scenario["name"], iteration) % (2 ** 32)
    bootstrap_seed = stable_seed(
        policy["seed_namespace"], "resampling", scenario["name"], iteration) % (2 ** 32)
    panels, strata = simulate_panels(policy, scenario, seed)
    result = paired_refit_intervals(
        panels, strata, [tuple(pair) for pair in policy["comparisons"]],
        draws=policy["bootstrap_draws"], seed=bootstrap_seed,
        regularization=tuple(policy["regularization"]), maximum_seconds=policy["maximum_case_seconds"])
    comparisons, p_values = [], []
    for row in result["results"]:
        se = row["candidate_corrected_standard_error"]
        p = (float(t.sf(row["estimate"] / se, result["runs"] - 1)) if se else
             0. if row["estimate"] > 0 else 1.)
        p_values.append(p)
        comparisons.append({
            "left": row["left"], "right": row["right"], "estimate": row["estimate"],
            "percentile_95": row["crossed_refit_percentile_95"],
            "candidate_centered_t_95": row["candidate_centered_t_95"],
            "one_sided_null_p": p,
        })
    rejected = holm_rejections(p_values, policy["alpha"])
    return {
        "scenario": scenario["name"], "iteration": iteration,
        "data_seed": seed, "bootstrap_seed": bootstrap_seed,
        "comparisons": comparisons, "holm_rejections": rejected,
        "family_any_rejection": any(rejected),
        "model_fits": result["model_fits"], "elapsed_seconds": result["elapsed_seconds"],
    }


def simulation_job(job):
    return one_simulation(*job)


def summarize(rows, policy):
    output = {}
    for scenario in policy["scenarios"]:
        selected = sorted((row for row in rows if row["scenario"] == scenario["name"]),
                          key=lambda row: row["iteration"])
        if [row["iteration"] for row in selected] != list(range(policy["simulations"])):
            raise ValueError("Coverage reports require every prespecified simulation.")
        n = len(selected)
        summaries = []
        for index, pair in enumerate(policy["comparisons"]):
            items = [row["comparisons"][index] for row in selected]
            summary = {"left": pair[0], "right": pair[1],
                       "mean_estimate": statistics.mean(row["estimate"] for row in items)}
            for name in ("percentile_95", "candidate_centered_t_95"):
                covered = sum(row[name][0] <= 0 <= row[name][1] for row in items)
                value = covered / n
                summary[name] = {
                    "coverage": value, "coverage_mcse": math.sqrt(value * (1 - value) / n),
                    "mean_width": statistics.mean(row[name][1] - row[name][0] for row in items),
                }
            summary["unadjusted_one_sided_false_positive_rate"] = sum(
                row["one_sided_null_p"] <= policy["alpha"] for row in items) / n
            summary["holm_false_positive_rate"] = sum(row["holm_rejections"][index] for row in selected) / n
            summaries.append(summary)
        fwer = sum(row["family_any_rejection"] for row in selected) / n
        output[scenario["name"]] = {
            "simulations": n, "comparisons": summaries, "holm_family_error_rate": fwer,
            "family_error_mcse": math.sqrt(fwer * (1 - fwer) / n),
            "mean_seconds_per_simulation": statistics.mean(row["elapsed_seconds"] for row in selected),
            "total_model_fits": sum(row["model_fits"] for row in selected),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = read_json(args.policy)
    if (file_digest(Path(__file__)) != policy["processor_sha256"]
            or file_digest(Path(__file__).with_name("refit_auc.py")) != policy["refit_source_sha256"]
            or policy["simulations"] < 100 or policy["bootstrap_draws"] < 100
            or not 1 <= policy["workers"] <= 8):
        raise ValueError("Source, simulation count or resource envelope differs.")
    args.output.mkdir(parents=True, exist_ok=False)
    state_path = args.output / "state.json"
    state = {
        "status": "running", "pid": os.getpid(), "policy_sha256": file_digest(args.policy),
        "started_at": datetime.now(timezone.utc).isoformat(), "completed": 0,
        "total": len(policy["scenarios"]) * policy["simulations"],
    }
    atomic_json(state_path, state)
    started, rows = time.monotonic(), []
    try:
        # Pool's context manager terminates workers on exceptions, including a
        # timeout. Do not let an executor's implicit shutdown wait out queued jobs.
        with multiprocessing.get_context("spawn").Pool(policy["workers"]) as pool:
            jobs = [(policy, scenario, iteration)
                    for scenario in policy["scenarios"] for iteration in range(policy["simulations"])]
            pending = pool.imap_unordered(simulation_job, jobs, chunksize=1)
            with (args.output / "simulations.jsonl").open("x") as stream:
                import json
                for _ in jobs:
                    remaining = policy["maximum_wall_seconds"] - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError("Null calibration exceeded its wall-time bound.")
                    row = pending.next(timeout=remaining)
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    state.update(completed=len(rows), elapsed_seconds=time.monotonic() - started)
                    atomic_json(state_path, state)
        report = {
            "status": "completed_structural_null_calibration_not_main_method_selection",
            "policy_sha256": file_digest(args.policy),
            "simulations_sha256": file_digest(args.output / "simulations.jsonl"),
            "scenarios": summarize(rows, policy), "limitations": policy["limitations"],
        }
        atomic_json(args.output / "report.json", report)
        state.update(status="complete", report_sha256=file_digest(args.output / "report.json"),
                     finished_at=datetime.now(timezone.utc).isoformat())
        atomic_json(state_path, state)
    except BaseException as error:
        state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}")
        atomic_json(state_path, state)
        raise


if __name__ == "__main__":
    main()
