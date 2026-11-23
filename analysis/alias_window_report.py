"""Candidate-clustered descriptive uncertainty for the fixed retrieval sensitivity."""
from collections import defaultdict
import math
import random


CONDITIONS = (
    "labels-distance-100", "aliases-distance-100",
    "labels-distance-1000", "aliases-distance-1000",
)


def percentile(values, probability):
    values = sorted(values)
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def retrieval_summary(sample, rows, *, draws=5000, seed=2026102723):
    """Resample candidates within relation strata, keeping all conditions paired.

    Population weights refer to the archived metadata candidate frame. The
    intervals neither certify API completeness nor quantify corpus-wide recall.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("A positive bootstrap draw count is required.")
    by_id = {row["candidate_id"]: row for row in sample}
    observed = {(row["candidate_id"], row["condition"]): row for row in rows}
    if (len(by_id) != len(sample) or not sample or len(observed) != len(rows)
            or set(observed) != {(cid, condition) for cid in by_id for condition in CONDITIONS}):
        raise ValueError("The complete unique candidate/condition grid is required.")
    strata = defaultdict(list)
    ids = sorted(by_id)
    weights = []
    for i, cid in enumerate(ids):
        row = by_id[cid]
        probability = row["inclusion_probability"]
        if not 0 < probability <= 1:
            raise ValueError("Invalid candidate inclusion probability.")
        if probability != row["relation_sample_size"] / row["relation_population"]:
            raise ValueError("Stratum and inclusion probability disagree.")
        strata[row["relation"]].append(i)
        weights.append(1 / probability)
        for condition in CONDITIONS:
            entry = observed[cid, condition]
            if (entry["relation"] != row["relation"]
                    or entry["candidate_inclusion_probability"] != probability):
                raise ValueError("Condition metadata differs from the sampled candidate.")
    for indices in strata.values():
        first = by_id[ids[indices[0]]]
        if any(by_id[ids[i]]["relation_population"] != first["relation_population"]
               or by_id[ids[i]]["relation_sample_size"] != len(indices) for i in indices):
            raise ValueError("Stratum sample sizes or population sizes disagree.")

    metrics, overview = {}, {}
    for condition in CONDITIONS:
        entries = [observed[cid, condition] for cid in ids]
        overview[condition] = {
            "candidates": len(ids),
            "candidates_with_returned_pointers": sum(row["returned_pointer_count"] > 0 for row in entries),
            "approximate_conditions": sum(row["approx"] for row in entries),
            "complete_frames_by_api": sum(row["complete_frame_by_api"] for row in entries),
            "sampled_pointer_pairs": sum(row["sampled_pointer_pairs"] for row in entries),
            "verified_nested_pairs": sum(row["verified_nested_pairs"] for row in entries),
            "retrieved_windows": sum(row["window_availability"].get("retrieved", 0) for row in entries),
            "full_document_windows": sum(row["full_document_windows"] for row in entries),
        }
        for name, values in (
                ("any_returned_pointer", [row["returned_pointer_count"] > 0 for row in entries]),
                ("approximate", [row["approx"] for row in entries]),
                ("api_declared_complete", [row["complete_frame_by_api"] for row in entries])):
            metrics[f"{condition}/{name}"] = ([w * value for w, value in zip(weights, values)], weights)

    contrasts = {
        "aliases_minus_labels_distance_100": ("labels-distance-100", "aliases-distance-100"),
        "aliases_minus_labels_distance_1000": ("labels-distance-1000", "aliases-distance-1000"),
        "distance_1000_minus_100_labels": ("labels-distance-100", "labels-distance-1000"),
        "distance_1000_minus_100_aliases": ("aliases-distance-100", "aliases-distance-1000"),
    }
    pairs = {}
    for name, (before, after) in contrasts.items():
        left = [observed[cid, before] for cid in ids]
        right = [observed[cid, after] for cid in ids]
        differences = [int(b["returned_pointer_count"] > 0) - int(a["returned_pointer_count"] > 0)
                       for a, b in zip(left, right)]
        metrics[name + "/any_returned_pointer_change"] = (
            [w * difference for w, difference in zip(weights, differences)], weights)
        eligible = [a["complete_frame_by_api"] and b["complete_frame_by_api"]
                    for a, b in zip(left, right)]
        counts = [(b["exact_union_pointer_count"] - a["exact_union_pointer_count"]) if ok else 0
                  for a, b, ok in zip(left, right, eligible)]
        metrics[name + "/pointer_count_change_on_api_complete_pairs"] = (
            [w * count for w, count in zip(weights, counts)],
            [w if ok else 0 for w, ok in zip(weights, eligible)])
        pairs[name] = {
            "before": before, "after": after, "candidate_pairs": len(ids),
            "api_complete_candidate_pairs": sum(eligible),
            "new_nonzero_frames": sum(d == 1 for d in differences),
            "lost_nonzero_frames": sum(d == -1 for d in differences),
        }

    def ratio(numerator, denominator, selected):
        divisor = sum(denominator[i] for i in selected)
        return sum(numerator[i] for i in selected) / divisor if divisor else None

    rng = random.Random(seed)
    distributions = {name: [] for name in metrics}
    for _ in range(draws):
        selected = [rng.choice(indices) for _, indices in sorted(strata.items()) for _ in indices]
        for name, (numerator, denominator) in metrics.items():
            value = ratio(numerator, denominator, selected)
            if value is not None:
                distributions[name].append(value)
    results = {}
    for name, (numerator, denominator) in metrics.items():
        values = distributions[name]
        results[name] = {
            "estimate": ratio(numerator, denominator, range(len(ids))),
            "percentile_95": [percentile(values, .025), percentile(values, .975)] if values else None,
            "valid_bootstrap_draws": len(values), "undefined_bootstrap_draws": draws - len(values),
        }
    return {
        "status": "raw_retrieval_descriptive_statistics_semantic_validation_pending",
        "conditions": overview, "paired_contrasts": pairs, "weighted_statistics": results,
        "bootstrap_draws": draws, "bootstrap_seed": seed, "candidate_count": len(ids),
        "metadata_frame_size": sum(by_id[ids[indices[0]]]["relation_population"] for indices in strata.values()),
        "interpretation": [
            "Weights and inference refer only to the archived metadata candidate frame.",
            "Candidates are resampled within relation strata with all their conditions kept together.",
            "Intervals are descriptive, unadjusted percentile intervals, not primary hypothesis tests.",
            "Complete-frame count contrasts condition on both API completeness declarations.",
            "Returned pointers are neither verified entity mentions nor affirmative fact assertions.",
            "API declarations and these intervals do not establish complete corpus recall.",
        ],
    }
