"""Diagnostic factorial contrasts with shared unit/run resampling.

Rows must already average repeated prompts within a unit and model. A unit's
bootstrap weight is shared across all runs. Relation/randomization strata are
kept fixed. Percentile intervals are approximate; the run-level t interval is
reported separately because three or six training runs provide limited evidence
about between-run variability. This is not an exact randomization test.
"""

from collections import Counter, defaultdict
import math
import random
import statistics


def quantile(values, probability):
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    left = math.floor(index)
    right = math.ceil(index)
    return ordered[left] * (right - index) + ordered[right] * (index - left) \
        if left != right else ordered[left]


def estimate_contrast(rows, coefficients, weights=None):
    by_cell = defaultdict(list)
    for row in rows:
        cell = tuple(row["cell"])
        if cell in coefficients:
            by_cell[cell].append((row["value"], 1 if weights is None else weights[row["unit_id"]]))
    result = 0.0
    for cell, coefficient in coefficients.items():
        denominator = sum(weight for _, weight in by_cell[cell])
        if denominator == 0:
            raise ValueError("Missing weighted exposure cell.")
        result += coefficient * math.fsum(value * weight for value, weight in by_cell[cell]) / denominator
    return result


def crossed_interval(rows, coefficients, *, draws=2000, seed=20261026):
    if draws < 100:
        raise ValueError("Use at least 100 bootstrap draws.")
    seen, unit_strata = set(), {}
    by_run = defaultdict(list)
    for row in rows:
        key = (row["run"], row["unit_id"])
        if key in seen:
            raise ValueError("Average repeated measurements within unit/run before resampling.")
        seen.add(key)
        if not math.isfinite(row["value"]):
            raise ValueError("Nonfinite measurement.")
        uid, stratum = row["unit_id"], row["stratum"]
        if unit_strata.setdefault(uid, stratum) != stratum:
            raise ValueError("A unit changed its randomization stratum between runs.")
        by_run[row["run"]].append(row)
    if len(by_run) < 2:
        raise ValueError("Need at least two independent runs for crossed uncertainty.")
    units = set(unit_strata)
    if any({r["unit_id"] for r in observations} != units for observations in by_run.values()):
        raise ValueError("All runs must contain the same units; do not silently drop missing outputs.")
    strata = defaultdict(list)
    for uid, stratum in sorted(unit_strata.items()):
        strata[stratum].append(uid)
    runs = sorted(by_run)
    estimates = {run: estimate_contrast(by_run[run], coefficients) for run in runs}
    point = statistics.mean(estimates.values())
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        weights = Counter()
        for ids in strata.values():
            weights.update(rng.choices(ids, k=len(ids)))
        sampled = {run: estimate_contrast(by_run[run], coefficients, weights) for run in runs}
        samples.append(statistics.mean(sampled[run] for run in rng.choices(runs, k=len(runs))))
    # The current approved experiment uses at most six independent runs.
    t95 = {1: 12.706204736, 2: 4.30265273, 3: 3.182446305,
           4: 2.776445105, 5: 2.570581836}
    df = len(runs) - 1
    run_interval = None
    if df in t95:
        width = t95[df] * statistics.stdev(estimates.values()) / math.sqrt(len(runs))
        run_interval = [point - width, point + width]
    return {
        "estimate": point, "run_estimates": estimates, "runs": len(runs), "units": len(units),
        "bootstrap_draws": draws, "seed": seed,
        "crossed_percentile_95": [quantile(samples, .025), quantile(samples, .975)],
        "crossed_percentile_90": [quantile(samples, .05), quantile(samples, .95)],
        "run_level_t_95": run_interval,
        "method": "Crossed run/unit bootstrap; unit weights shared across runs and stratified "
                  "by relation and base assignment cell.",
        "limitations": [
            "Approximate diagnostic intervals; limited run replication can understate uncertainty.",
            "Run-level t interval is conditional on this item panel; it is a sensitivity analysis.",
            "No exact randomization interpretation and no multiple-comparison adjustment here.",
        ],
    }


def factorial_coefficients(entity_doses=(64, 256), fact_doses=(0, 4, 16)):
    lo, hi = entity_doses
    zero, low, high = fact_doses
    if zero != 0:
        raise ValueError("Expected a zero-exposure control.")
    return {
        "acquisition_high_vs_zero": {(m, f): sign / 2 for m in entity_doses
                                     for f, sign in ((zero, -1), (high, 1))},
        "entity": {(m, f): sign / 2 for m, sign in ((lo, -1), (hi, 1))
                   for f in (low, high)},
        "fact": {(m, f): sign / 2 for m in entity_doses
                 for f, sign in ((low, -1), (high, 1))},
        "interaction": {(lo, low): 1, (lo, high): -1, (hi, low): -1, (hi, high): 1},
    }
