"""Candidate-ranking and likelihood-gain checks for completed pilot diagnostics."""

import argparse
from collections import defaultdict
from pathlib import Path
import math
import statistics

from analysis.crossed_intervals import crossed_interval, factorial_coefficients
from analysis.diagnostics_queue import verified_complete
from analysis.pilot_report import verify_exposure
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl


def summarize_units(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["family"] != "entity_cue":
            groups[row["unit_id"], row["family"], row["template"]].append(row)
    values = defaultdict(lambda: defaultdict(list))
    for (unit, family, template), candidates in groups.items():
        if (len(candidates) != 4 or {row["candidate"] for row in candidates} != set(range(4))
                or sum(row["is_target"] for row in candidates) != 1):
            raise ValueError("Need four candidates and exactly one designated object per wording.")
        target = next(row for row in candidates if row["is_target"])
        for field, suffix in (("log_probability", "sum"), ("mean_log_probability", "mean")):
            if any(not math.isfinite(row[field]) for row in candidates):
                raise ValueError("Nonfinite diagnostic likelihood.")
            best = max(row[field] for row in candidates)
            ties = sum(row[field] == best for row in candidates)
            score = 1 / ties if target[field] == best else 0
            values[unit][f"{family}_rank_accuracy_{suffix}"].append(score)
            values[unit][f"{family}_target_logp_{suffix}"].append(target[field])
            decoys = [row[field] for row in candidates if not row["is_target"]]
            values[unit][f"{family}_target_minus_mean_decoy_{suffix}"].append(
                target[field] - statistics.mean(decoys))
    result = {}
    for unit, metrics in values.items():
        for family, templates in (("training_assertion", 4), ("heldout_assertion", 2),
                                  ("answer_likelihood", 1)):
            if len(metrics[f"{family}_rank_accuracy_sum"]) != templates:
                raise ValueError("Missing wording or candidate family.")
        result[unit] = {key: statistics.mean(value) for key, value in metrics.items()}
    return result


def gains_from_original(scores, original):
    """Subtract the matched original unit, including discrete rank measures."""
    if set(scores) != set(original):
        raise ValueError("Original and trained diagnostics must have identical units.")
    result = {}
    for unit, values in scores.items():
        if set(values) != set(original[unit]):
            raise ValueError("Original and trained diagnostic metrics differ.")
        result[unit] = {
            key + "_gain_from_original": value - original[unit][key]
            for key, value in values.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh report output.")
    design, units = load_design(args.design)
    if design.units != 192 or any(not u.unit_id.startswith("pilot:") for u in units):
        raise SystemExit("This report is restricted to pilot data.")
    model = read_json(args.pilot / "sources/pins.json")["model"]
    models, pending, by_rate = {}, [], defaultdict(lambda: defaultdict(list))
    baseline = None
    for name in ["original", *[f"run-{i:02d}" for i in range(6)], "background"]:
        folder = args.diagnostics / name
        if not (folder / "complete.json").exists():
            pending.append(name)
            continue
        exposure = None
        if name == "original":
            identity = {"model": model["repository"], "revision": model["revision"]}
        else:
            identity, exposure = verify_exposure(args.pilot, name)
        verified_complete(folder, args.tasks, identity)
        unit_scores = summarize_units(read_jsonl(folder / "scores.jsonl"))
        if set(unit_scores) != {u.unit_id for u in units}:
            raise ValueError("Incomplete diagnostic unit coverage.")
        if name == "original":
            baseline = unit_scores
        keys = sorted(next(iter(unit_scores.values())))
        models[name] = {
            "identity": identity, "n_units": len(units),
            "means": {key: statistics.mean(row[key] for row in unit_scores.values()) for key in keys},
            "complete_sha256": file_digest(folder / "complete.json"),
        }
        if name.startswith("run-"):
            run = int(name[-2:])
            gains = gains_from_original(unit_scores, baseline) if baseline is not None else {}
            for unit in units:
                scores = dict(unit_scores[unit.unit_id])
                if baseline is not None:
                    scores.update(gains[unit.unit_id])
                for key, value in scores.items():
                    by_rate[str(exposure["learning_rate"])][key].append({
                        "run": run, "unit_id": unit.unit_id,
                        "stratum": (unit.relation, unit.base_cell),
                        "cell": assigned_cell(design, unit, run), "value": value,
                    })
    contrast = factorial_coefficients(design.entity_doses, design.fact_doses)["acquisition_high_vs_zero"]
    contrasts = {}
    for rate, metrics in by_rate.items():
        contrasts[rate] = {}
        for key, rows in metrics.items():
            if len({row["run"] for row in rows}) >= 2:
                contrasts[rate][key] = crossed_interval(rows, contrast)
    atomic_json(args.output, {
        "status": "partial_diagnostics" if pending else "pilot_diagnostics",
        "analysis_source_sha256": file_digest(Path(__file__)),
        "tasks_sha256": file_digest(args.tasks), "models": models,
        "pending_models": pending, "high_minus_zero_by_learning_rate": contrasts,
        "interpretation": [
            "Candidate ranks and likelihood gains diagnose learning/wording transfer.",
            "Exact training wording is not the primary acquisition endpoint.",
            "Ties receive fractional credit; wordings are averaged within each unit.",
            "Summed and token-mean likelihoods answer different questions; both are retained.",
            "Raw high-versus-zero contrasts are not changes from the original checkpoint.",
            "Gain contrasts subtract the matched original unit before comparing exposure cells.",
            "Target-minus-mean-decoy scores distinguish target-specific changes from shared "
            "candidate likelihood gains; they are not calibrated correctness probabilities.",
            "No multiplicity correction or confirmatory hypothesis decision is made here.",
        ],
    })
    print(f"Reported {len(models)} completed checkpoints; {len(pending)} pending.")


if __name__ == "__main__":
    main()
