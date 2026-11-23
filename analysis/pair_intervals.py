"""Pilot diagnostics for collapsed comparison edges sharing endpoint units.

The graph is treated as fixed. Node weights are shared across endpoint roles
and training runs. This approximate resampling procedure needs coverage checks
in the planned precision simulation before confirmatory use.
"""

from collections import Counter, defaultdict
import math
import random
import statistics

from analysis.crossed_intervals import quantile


def relation_balanced_mean(edges, weights=None):
    groups = defaultdict(list)
    for edge in edges:
        weight = 1 if weights is None else weights[edge["unit_a"]] * weights[edge["unit_b"]]
        groups[edge["relation"]].append((edge["value"], weight))
    means = []
    for pairs in groups.values():
        denominator = sum(weight for _, weight in pairs)
        if not denominator:
            raise ValueError("A resampled relation has no observed comparison edge.")
        means.append(math.fsum(value * weight for value, weight in pairs) / denominator)
    return statistics.mean(means)


def pair_interval(edges, unit_strata, *, draws=2000, seed=20261026):
    if draws < 100 or not edges:
        raise ValueError("Need a nonempty graph and at least 100 draws.")
    by_run, seen = defaultdict(list), set()
    comparisons = {row["comparison"] for row in edges}
    if len(comparisons) != 1:
        raise ValueError("Analyze one comparison family at a time.")
    for edge in edges:
        a, b = edge["unit_a"], edge["unit_b"]
        if a == b or a not in unit_strata or b not in unit_strata:
            raise ValueError("Invalid comparison endpoint.")
        if not math.isfinite(edge["value"]) or not 0 <= edge["value"] <= 1:
            raise ValueError("Expected finite preference probability.")
        key = (edge["run"], *sorted((a, b)))
        if key in seen:
            raise ValueError("Collapse wordings and both orientations before resampling.")
        seen.add(key)
        by_run[edge["run"]].append(edge)
    if not 2 <= len(by_run) <= 6:
        raise ValueError("This diagnostic supports two to six independent pilot runs.")
    relations = {row["relation"] for row in edges}
    if any({row["relation"] for row in rows} != relations for rows in by_run.values()):
        raise ValueError("Every run must cover the same relation families.")
    strata = defaultdict(list)
    for uid, group in sorted(unit_strata.items()):
        strata[tuple(group)].append(uid)
    runs = sorted(by_run)
    per_run = {run: relation_balanced_mean(by_run[run]) for run in runs}
    point = statistics.mean(per_run.values())
    rng, samples, discarded = random.Random(seed), [], 0
    while len(samples) < draws:
        weights = Counter()
        for members in strata.values():
            weights.update(rng.choices(members, k=len(members)))
        try:
            estimates = {run: relation_balanced_mean(by_run[run], weights) for run in runs}
        except ValueError:
            discarded += 1
            if discarded > draws:
                raise ValueError("Graph too sparse for stable nonempty resampling.")
            continue
        samples.append(statistics.mean(estimates[run] for run in rng.choices(runs, k=len(runs))))
    t95 = {1: 12.706204736, 2: 4.30265273, 3: 3.182446305,
           4: 2.776445105, 5: 2.570581836}
    width = t95[len(runs) - 1] * statistics.stdev(per_run.values()) / math.sqrt(len(runs))
    return {
        "status": "pilot_fixed_graph_diagnostic_coverage_not_validated",
        "comparison": next(iter(comparisons)), "estimate": point,
        "chance_centered_estimate": point - .5, "run_estimates": per_run,
        "crossed_node_run_percentile_95": [quantile(samples, .025), quantile(samples, .975)],
        "crossed_node_run_percentile_90": [quantile(samples, .05), quantile(samples, .95)],
        "run_level_t_95": [point - width, point + width],
        "runs": len(runs), "relations": len(relations), "collapsed_edges": len(edges),
        "unit_universe": len(unit_strata), "draws": draws, "seed": seed,
        "discarded_zero_edge_draws": discarded,
        "requires_sparse_graph_investigation": discarded / (draws + discarded) > .01,
        "method": "Stratified endpoint-node resampling with product endpoint weights shared "
                  "across runs, equal relation weighting, and independent training-run resampling.",
        "limitations": [
            "Conditions on the observed comparison graph rather than generating unobserved edges.",
            "Percentile coverage is not established; require simulation before confirmation.",
            "Repeated prompts and reversed orders must already be averaged into one edge.",
            "Sparse draws with an empty relation are discarded and their frequency is reported.",
            "Run-level interval conditions on this item panel; limited run counts remain a constraint.",
            "No exact randomization or equivalence conclusion is issued here.",
        ],
    }
