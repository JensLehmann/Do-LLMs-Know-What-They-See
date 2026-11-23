"""Paired prompt/run uncertainty for complete official retention score panels."""
import random
import statistics

from analysis.crossed_intervals import quantile
from analysis.main_inference import analysis_seed, summarize_bootstrap

TREATMENTS = tuple(f"run-{run:02d}" for run in range(6))
MODELS = ("original", "matched-control", *TREATMENTS)
METRICS = ("strict_prompt_accuracy", "strict_instruction_accuracy",
           "loose_prompt_accuracy", "loose_instruction_accuracy", "token_limit_fraction")
ARRAYS = ("strict_prompt", "strict_instruction", "loose_prompt", "loose_instruction", "capped")


def retention_intervals(unit_ids, instruction_counts, panels, *, benchmark, draws=5000):
    """Resample whole prompts jointly across models/modes, then six treatment runs.

    Original/control comparisons use prompt-only intervals conditional on those
    single checkpoints. They never receive six independent model replications.
    Provenance and official-score verification are required in the disk adapter.
    """
    import numpy as np

    if (benchmark not in {"ifeval", "ifbench"} or type(draws) is not int or draws < 100
            or not unit_ids or len(set(unit_ids)) != len(unit_ids) or set(panels) != set(MODELS)):
        raise ValueError("Require both benchmarks' named scope and the complete eight-model score panel.")
    instructions = np.asarray(instruction_counts, dtype=float)
    if (instructions.shape != (len(unit_ids),) or not np.isfinite(instructions).all()
            or np.any(instructions < 1) or np.any(instructions != np.floor(instructions))):
        raise ValueError("Every prompt requires its complete positive instruction count.")
    arrays = []
    for name in MODELS:
        values = np.asarray([panels[name][field] for field in ARRAYS], dtype=float)
        if values.shape != (5, len(unit_ids)) or not np.isfinite(values).all():
            raise ValueError("Every model must cover the same complete ordered prompt frame.")
        if not np.isin(values[[0, 2, 4]], [0., 1.]).all():
            raise ValueError("Prompt success and token-cap outcomes must be binary.")
        for prompt, counts in ((values[0], values[1]), (values[2], values[3])):
            if (np.any(counts < 0) or np.any(counts > instructions)
                    or np.any(counts != np.floor(counts))
                    or not np.array_equal(prompt, (counts == instructions).astype(float))):
                raise ValueError("Prompt and instruction outcomes are inconsistent.")
        arrays.append(values)
    arrays = np.stack(arrays)

    def estimate(weights):
        prompt_weight = float(weights.sum())
        instruction_weight = float(np.sum(weights * instructions))
        denominators = np.asarray([prompt_weight, instruction_weight, prompt_weight,
                                   instruction_weight, prompt_weight])
        return np.sum(arrays * weights[None, None, :], axis=2) / denominators[None, :]

    point = estimate(np.ones(len(unit_ids)))
    seed = analysis_seed("retention/" + benchmark + "/paired_prompt_run")
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    pooled = {(scope, metric): [] for scope in ("raw", "minus_original", "minus_matched_control")
              for metric in range(5)}
    fixed = {(scope, metric): [] for scope in ("original", "matched-control", "control_minus_original")
             for metric in range(5)}
    for _ in range(draws):
        weights = np.bincount(unit_rng.choices(range(len(unit_ids)), k=len(unit_ids)),
                              minlength=len(unit_ids))
        values = estimate(weights)
        selected = run_rng.choices(range(6), k=6)
        sampled = values[2:][selected]
        means = np.mean(sampled, axis=0)
        original_differences = np.mean(sampled - values[0], axis=0)
        control_differences = np.mean(sampled - values[1], axis=0)
        for metric in range(5):
            pooled["raw", metric].append(float(means[metric]))
            pooled["minus_original", metric].append(float(original_differences[metric]))
            pooled["minus_matched_control", metric].append(float(control_differences[metric]))
            fixed["original", metric].append(float(values[0, metric]))
            fixed["matched-control", metric].append(float(values[1, metric]))
            fixed["control_minus_original", metric].append(float(values[1, metric] - values[0, metric]))
    results = {}
    for (scope, metric), samples in pooled.items():
        baseline = point[0, metric] if scope == "minus_original" else (
            point[1, metric] if scope == "minus_matched_control" else 0.)
        estimates = {run: float(point[2 + run, metric] - baseline) for run in range(6)}
        name = scope + "/" + METRICS[metric]
        results[name] = summarize_bootstrap(
            "retention/" + benchmark + "/" + name, estimates, samples, draws=draws,
            unit_count=len(unit_ids), seed=seed)
    conditional = {}
    for (scope, metric), samples in fixed.items():
        value = point[1, metric] - point[0, metric] if scope == "control_minus_original" else (
            point[0 if scope == "original" else 1, metric])
        conditional[scope + "/" + METRICS[metric]] = {
            "estimate": float(value), "bootstrap_estimates": samples, "draws": draws, "seed": seed,
            "prompt_resampling_percentile_95": [quantile(samples, .025), quantile(samples, .975)],
            "standard_error": statistics.stdev(samples), "discarded_draws": 0,
            "scope": "Conditional on fixed original/control checkpoints; no between-training-run inference.",
        }
    return {
        "status": "complete_main_retention_intervals_fixed_baseline_inference_separate",
        "benchmark": benchmark, "prompts": len(unit_ids), "instructions": int(instructions.sum()),
        "draws": draws, "seed": seed, "independent_treatment_checkpoints": 6,
        "independent_original_checkpoints": 1, "independent_matched_control_checkpoints": 1,
        "point_metrics": {name: {metric: float(point[index, j]) for j, metric in enumerate(METRICS)}
                          for index, name in enumerate(MODELS)},
        "treatment_results": results, "fixed_checkpoint_results": conditional,
        "limitations": [
            "Prompts are the resampled units; instructions within each prompt stay together.",
            "Strict/loose scoring and every capped response remain unchanged.",
            "The six-run corrected intervals retain the documented finite-run approximation limits.",
            "Prompt-only baseline intervals condition on the one original and one control checkpoint.",
            "Empirical-bootstrap degeneracy does not establish distribution-free certainty.",
            "No extra primary tests, noninferiority decision or training exclusion is introduced.",
        ],
    }
