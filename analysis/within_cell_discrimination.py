"""Post-analysis, crossed-unit/run concordance from frozen 32B observations."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import rankdata, t


OBSERVATIONS_SHA = "af2c8e31f297ebb63faf92c067bb1c848779ab6e8b2a684ef826ca8acf3ccc87"
REPORT_SHA = "62f72ee575eda48baa0162602bddf8ffb2ad99375ac92258b903e832cd27e5d5"
SCORES = ("familiarity", "numeric_confidence", "familiarity_generated")
MODELS = tuple(f"run-{i:02d}" for i in range(6))
SEED = 2026103101


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rank_auc(outcome, score):
    """Independent rank-sum implementation for unstratified checks."""
    y, score = np.asarray(outcome, dtype=int), np.asarray(score, dtype=float)
    valid = np.isfinite(score)
    y, score = y[valid], score[valid]
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        return None
    ranks = rankdata(score, method="average")
    return float((ranks[y == 1].sum() - positive * (positive + 1) / 2)
                 / (positive * negative))


def pair_kernels(outcome, score):
    """One orientation per correct/incorrect pair; missing scores stay explicit."""
    y, score = np.asarray(outcome, dtype=int), np.asarray(score, dtype=float)
    eligible = (y[:, None] == 1) & (y[None, :] == 0)
    valid = np.isfinite(score)
    observed = eligible & valid[:, None] & valid[None, :]
    ties = observed & (score[:, None] == score[None, :])
    wins = observed & (score[:, None] > score[None, :])
    concordance = wins.astype(float) + 0.5 * ties
    return concordance, observed.astype(float), ties.astype(float), eligible.astype(float)


def interval(point, samples, run_points):
    failed = int((~np.isfinite(samples)).sum())
    result = {
        "estimate": point,
        "run_estimates": run_points.tolist(),
        "draws": len(samples),
        "failed_draws": failed,
    }
    if failed or not np.isfinite(run_points).all():
        return {**result, "status": "incomplete_uncertainty"}
    se = float(samples.std(ddof=1) * math.sqrt(6 / 5))
    critical = float(t.ppf(0.975, 5))
    run_se = float(run_points.std(ddof=1) / math.sqrt(6))
    return {
        **result, "status": "complete",
        "corrected_crossed_standard_error": se,
        "approximate_t95": [point - critical * se, point + critical * se],
        "crossed_percentile95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "run_only_t95": [point - critical * run_se, point + critical * run_se],
    }


def load_panels(path):
    panels = defaultdict(dict)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        model, uid = row["model"], row["unit_id"]
        if uid in panels[model]:
            raise ValueError("Duplicate unit/model.")
        panels[model][uid] = row
    if set(panels) != {*MODELS, "original32B"}:
        raise ValueError("Unexpected model panel.")
    ids = sorted(panels[MODELS[0]])
    if len(ids) != 1728 or any(set(panel) != set(ids) for panel in panels.values()):
        raise ValueError("Incomplete fixed test population.")
    groups = defaultdict(list)
    for index, uid in enumerate(ids):
        first = panels[MODELS[0]][uid]
        group = (first["relation"], first["base_cell"])
        for model in panels:
            row = panels[model][uid]
            if (row["relation"], row["base_cell"]) != group or row["split"] != "test":
                raise ValueError("Changed unit identity.")
            if row["free_content"] not in (0, 1) or row["free_content"] != row["free_strict"]:
                raise ValueError("Incorrect outcome or unexpected scoring discrepancy.")
            for metric in SCORES:
                value = row[metric]
                if value is not None and not (math.isfinite(value) and 0 <= value <= 1):
                    raise ValueError("Score outside its permitted range.")
                if value is None and metric != "numeric_confidence":
                    raise ValueError("Unexpected missing familiarity score.")
        groups[group].append(index)
    if len(groups) != 96 or any(len(v) != 18 for v in groups.values()):
        raise ValueError("Unexpected relation/base-cell balance.")
    return panels, ids, groups


def compute(panels, ids, groups, draws):
    rng = np.random.default_rng(SEED)
    weights = {
        key: rng.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=draws)
        .astype(float)
        for key, indices in sorted(groups.items())
    }
    run_weights = rng.multinomial(6, np.full(6, 1 / 6), size=draws) / 6
    y = np.array([[panels[m][uid]["free_content"] for uid in ids] for m in MODELS])
    results = {}
    for metric in SCORES:
        values = np.array([
            [np.nan if panels[m][uid][metric] is None else panels[m][uid][metric]
             for uid in ids] for m in MODELS
        ])
        sample_numerators = np.zeros((draws, 6))
        sample_denominators = np.zeros((draws, 6))
        run_points, run_info, stratum_info = [], {}, []
        for run, model in enumerate(MODELS):
            totals = np.zeros(4)
            stratum_aucs, direct_aucs = [], []
            for key, indices in sorted(groups.items()):
                kernels = pair_kernels(y[run, indices], values[run, indices])
                counts = np.array([kernel.sum() for kernel in kernels])
                totals += counts
                observed_pairs = counts[1]
                expected = rank_auc(y[run, indices], values[run, indices])
                actual = float(counts[0] / observed_pairs) if observed_pairs else None
                if actual is not None:
                    if expected is None or not math.isclose(actual, expected, abs_tol=1e-12):
                        raise AssertionError("Pair and independent rank-sum AUC disagree.")
                    stratum_aucs.append(actual)
                direct_aucs.append(expected)
                stratum_info.append({
                    "model": model, "relation": key[0], "base_cell": key[1],
                    "observed_pairs": int(counts[1]), "all_pairs": int(counts[3]),
                    "tied_pairs": int(counts[2]), "concordance": actual,
                })
                w = weights[key]
                for target, kernel in zip(
                    (sample_numerators, sample_denominators), kernels[:2]
                ):
                    target[:, run] += np.einsum("bi,ij,bj->b", w, kernel, w, optimize=True)
            if totals[1] <= 0 or totals[3] <= 0:
                raise ValueError("A complete run lacks a correctness comparison.")
            point = float(totals[0] / totals[1])
            run_points.append(point)
            missing = int((~np.isfinite(values[run])).sum())
            affected_pairs = totals[3] - totals[1]
            run_info[model] = {
                "conditional_concordance": point,
                "unstratified_auc": rank_auc(y[run], values[run]),
                "equal_informative_stratum_auc": float(np.mean(stratum_aucs)),
                "informative_strata": len(stratum_aucs), "total_strata": len(groups),
                "observed_pairs": int(totals[1]), "all_pairs": int(totals[3]),
                "tied_pair_fraction": float(totals[2] / totals[1]),
                "missing_scores": missing,
                "missing_score_correct_answers": int(y[run, ~np.isfinite(values[run])].sum()),
                "missing_pair_outer_bound": [
                    float(totals[0] / totals[3]),
                    float((totals[0] + affected_pairs) / totals[3]),
                ],
            }
        run_points = np.asarray(run_points)
        resampled = np.full_like(sample_numerators, np.nan)
        np.divide(sample_numerators, sample_denominators, out=resampled,
                  where=sample_denominators > 0)
        # A missing required run statistic is never rescued by zero run weight.
        samples = (resampled * run_weights).sum(axis=1)
        results[metric] = {
            **interval(float(run_points.mean()), samples, run_points),
            "runs": run_info, "strata": stratum_info,
            "mean_unstratified_auc": float(np.mean([x["unstratified_auc"] for x in run_info.values()])),
            "mean_equal_informative_stratum_auc": float(np.mean([
                x["equal_informative_stratum_auc"] for x in run_info.values()
            ])),
            "missing_pair_outer_bound": np.mean(
                [x["missing_pair_outer_bound"] for x in run_info.values()], axis=0
            ).tolist(),
        }
        print(f"Completed {metric}: {results[metric]['estimate']:.6f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    if args.output.exists() or args.draws < 100:
        raise ValueError("Use a fresh output directory and at least 100 resamples.")
    observations, report_path = args.input / "unit-observations.jsonl", args.input / "report.json"
    if file_sha(observations) != OBSERVATIONS_SHA or file_sha(report_path) != REPORT_SHA:
        raise ValueError("Inputs do not match the verified main study.")
    panels, ids, groups = load_panels(observations)
    results = compute(panels, ids, groups, args.draws)
    report = {
        "status": "complete_exploratory_diagnostic",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": file_sha(args.plan), "source_sha256": file_sha(__file__),
        "observations_sha256": OBSERVATIONS_SHA, "main_report_sha256": REPORT_SHA,
        "units": len(ids), "models": list(MODELS), "seed": SEED,
        "outcome": "free_content", "results": results,
        "validation": "Every informative stratum verified against independent rank-sum AUC.",
        "limits": [
            "Post-analysis diagnostic, not a primary endpoint or equivalence test.",
            "Available-case numeric scores; affected pairs receive outer missingness bounds.",
            "Pair-weighted within runs, equally weighted across runs; fixed relation inventory.",
            "Matching relation and dose does not remove lexical difficulty or prove introspection.",
            "Familiarity targets exposure; correctness association does not change that construct.",
            "Approximate six-run t intervals; runs are not independent samples of model families.",
        ],
    }
    args.output.mkdir(parents=True)
    shutil.copy2(args.plan, args.output / "analysis-plan.md")
    shutil.copy2(__file__, args.output / Path(__file__).name)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    manifest = {p.name: file_sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
