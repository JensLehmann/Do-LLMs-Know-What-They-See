"""Paired AUC-gap intervals with shared test-unit and independent run resampling."""

from collections import Counter, defaultdict
import math
import random
import statistics

from analysis.crossed_intervals import quantile


def weighted_auc(labels, scores, weights):
    if not (len(labels) == len(scores) == len(weights)) or not labels:
        raise ValueError("AUC inputs must have matching nonempty lengths.")
    groups = defaultdict(lambda: [0.0, 0.0])
    for label, score, weight in zip(labels, scores, weights, strict=True):
        if label not in (0, 1) or not math.isfinite(score) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Invalid label, score, or weight.")
        groups[score][label] += weight
    negative = sum(value[0] for value in groups.values())
    positive = sum(value[1] for value in groups.values())
    if positive <= 0 or negative <= 0:
        raise ValueError("AUC requires positive weight in both classes.")
    below, concordant = 0.0, 0.0
    for score in sorted(groups):
        neg, pos = groups[score]
        concordant += pos * (below + .5 * neg)
        below += neg
    return concordant / (positive * negative)


def paired_auc_interval(rows, expected_by_run, unit_strata, left, right, *,
                        entity_dose=None, draws=2000, seed=20261026):
    """Expected sets come from the design, including legitimate F=0 exclusions."""
    if draws < 100:
        raise ValueError("Use at least 100 bootstrap draws.")
    by_run, seen = defaultdict(list), set()
    for row in rows:
        key = row["run"], row["unit_id"]
        if key in seen:
            raise ValueError("AUC observations must be unique unit/run pairs.")
        seen.add(key)
        expected = expected_by_run[row["run"]].get(row["unit_id"])
        if expected is None or expected != (row["label"], row["entity_dose"]):
            raise ValueError("AUC row does not match its assigned dose/label.")
        if entity_dose is None or row["entity_dose"] == entity_dose:
            by_run[row["run"]].append(row)
    expected_pairs = {(run, uid) for run, mapping in expected_by_run.items() for uid in mapping}
    if seen != expected_pairs or len(by_run) < 2:
        raise ValueError("Incomplete expected test coverage or fewer than two runs.")
    strata = defaultdict(list)
    for uid, stratum in sorted(unit_strata.items()):
        strata[stratum].append(uid)
    if any(uid not in unit_strata for _, uid in seen):
        raise ValueError("Missing test-unit randomization stratum.")
    def gap(observations, counts=None):
        weights = [1 if counts is None else counts[r["unit_id"]] for r in observations]
        labels = [r["label"] for r in observations]
        a = weighted_auc(labels, [r["scores"][left] for r in observations], weights)
        b = weighted_auc(labels, [r["scores"][right] for r in observations], weights)
        return a - b
    runs = sorted(by_run)
    estimates = {run: gap(by_run[run]) for run in runs}
    point = statistics.mean(estimates.values())
    unit_rng, run_rng = random.Random(seed), random.Random(seed + 1)
    samples = []
    for _ in range(draws):
        weights = Counter()
        for ids in strata.values():
            weights.update(unit_rng.choices(ids, k=len(ids)))
        gaps = {run: gap(by_run[run], weights) for run in runs}
        samples.append(statistics.mean(gaps[run] for run in run_rng.choices(runs, k=len(runs))))
    t95 = {1: 12.706204736, 2: 4.30265273, 3: 3.182446305,
           4: 2.776445105, 5: 2.570581836}
    interval = None
    if len(runs) - 1 in t95:
        width = t95[len(runs) - 1] * statistics.stdev(estimates.values()) / math.sqrt(len(runs))
        interval = [point - width, point + width]
    return {
        "left": left, "right": right, "estimate": point, "run_estimates": estimates,
        "runs": len(runs), "test_unit_universe": len(unit_strata), "entity_dose": entity_dose,
        "crossed_percentile_95": [quantile(samples, .025), quantile(samples, .975)],
        "crossed_percentile_90": [quantile(samples, .05), quantile(samples, .95)],
        "run_level_t_95": interval, "draws": draws, "seed": seed,
        "method": "Recompute paired weighted AUCs after resampling test units within relation/base-cell "
                  "strata with shared weights across models, then independently resample runs.",
        "limitations": [
            "Intervals condition on fitted readouts and the selected hyperparameters.",
            "Three pilot runs provide limited information about between-run variability.",
            "Nominal diagnostic intervals; no multiplicity adjustment or H2 decision.",
        ],
    }
