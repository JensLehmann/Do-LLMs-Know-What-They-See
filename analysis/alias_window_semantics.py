"""Paired semantic-detection sensitivity on the fixed alias/window sample."""
from collections import Counter, defaultdict
import random

from analysis.alias_window_report import CONDITIONS
from analysis.natural_inference import summarize

WINDOWS = (1024, 10000)
CONTRASTS = {
    "aliases_minus_labels_distance_100": ("labels-distance-100", "aliases-distance-100"),
    "aliases_minus_labels_distance_1000": ("labels-distance-1000", "aliases-distance-1000"),
    "distance_1000_minus_100_labels": ("labels-distance-100", "labels-distance-1000"),
    "distance_1000_minus_100_aliases": ("aliases-distance-100", "aliases-distance-1000"),
}


def semantic_summary(sample, conditions, memberships, annotations, *, draws=5000, seed=2026102723):
    candidates = {r["candidate_id"]: r for r in sample}
    condition_rows = {(r["candidate_id"], r["condition"]): r for r in conditions}
    judgments = {r["audit_id"]: r for r in annotations}
    if (len(candidates) != len(sample) or len(condition_rows) != len(conditions)
            or len(judgments) != len(annotations)
            or set(condition_rows) != {(c, k) for c in candidates for k in CONDITIONS}):
        raise ValueError("Require the unique complete fixed candidate/condition grid.")
    strata = defaultdict(list)
    for cid, row in candidates.items():
        if row["inclusion_probability"] != row["relation_sample_size"] / row["relation_population"]:
            raise ValueError("Candidate sampling probability differs.")
        strata[row["relation"]].append(cid)
    for ids in strata.values():
        if any(candidates[c]["relation_sample_size"] != len(ids) for c in ids):
            raise ValueError("Relation sample size differs.")
    groups, pairs = defaultdict(list), defaultdict(dict)
    seen = set()
    for row in memberships:
        cid, condition, width = row["candidate_id"], row["condition"], row["requested_window_tokens"]
        if cid not in candidates or condition not in CONDITIONS or width not in WINDOWS:
            raise ValueError("Membership is outside the frozen grid.")
        key = row["pair_id"], width
        if key in seen:
            raise ValueError("Repeated pointer/window membership.")
        seen.add(key)
        if row["candidate_inclusion_probability"] != candidates[cid]["inclusion_probability"]:
            raise ValueError("Membership sampling probability differs.")
        judgment = judgments.get(row.get("audit_id"), {}).get("judgment")
        if row["availability"] == "retrieved" and row.get("audit_id") not in judgments:
            raise ValueError("An accessible window has no completed annotation record.")
        label = judgment["passage_evidence"]["label"] if judgment else None
        unresolved = label in (None, "uncertain", "not_assessable", "conflicting")
        value = {"row": row, "affirmative": label == "asserted",
                 "unresolved": unresolved, "label": label}
        groups[cid, condition, width].append(value)
        pairs[row["pair_id"]][width] = value
    if any(set(pair) != set(WINDOWS) for pair in pairs.values()):
        raise ValueError("Require both archived windows for every sampled pointer pair.")
    cells, overview = {}, {}
    for condition in CONDITIONS:
        for width in WINDOWS:
            key = f"{condition}/window_{width}"
            cells[key] = {}
            for cid in candidates:
                group = groups[cid, condition, width]
                expected = condition_rows[cid, condition]["sampled_pointer_pairs"]
                if len(group) != expected:
                    raise ValueError("Condition pointer count and window memberships differ.")
                cells[key][cid] = {
                    "detected": int(any(x["affirmative"] for x in group)),
                    "uncertainty_upper": int(any(x["affirmative"] or x["unresolved"] for x in group)),
                }
            overview[key] = {
                "sampled_candidates": len(candidates),
                "candidates_with_assertion": sum(v["detected"] for v in cells[key].values()),
                "additional_uncertain_candidates": sum(
                    v["uncertainty_upper"] - v["detected"] for v in cells[key].values()),
                "window_labels": dict(Counter(
                    x["label"] for cid in candidates for x in groups[cid, condition, width])),
            }
    weights = {cid: 1 / r["inclusion_probability"] for cid, r in candidates.items()}
    metrics = {}
    for key, values in cells.items():
        for kind in ("detected", "uncertainty_upper"):
            metrics[key + "/" + kind] = (
                {cid: weights[cid] * v[kind] for cid, v in values.items()}, weights)
    for name, (before, after) in CONTRASTS.items():
        for width in WINDOWS:
            left, right = cells[f"{before}/window_{width}"], cells[f"{after}/window_{width}"]
            metrics[f"{name}/window_{width}/detection_change"] = (
                {cid: weights[cid] * (right[cid]["detected"] - left[cid]["detected"])
                 for cid in candidates}, weights)
    paired_windows = {}
    for condition in CONDITIONS:
        left, right = cells[f"{condition}/window_1024"], cells[f"{condition}/window_10000"]
        metrics[condition + "/wide_minus_narrow/candidate_detection_change"] = (
            {cid: weights[cid] * (right[cid]["detected"] - left[cid]["detected"])
             for cid in candidates}, weights)
        numerator, denominator = dict.fromkeys(candidates, 0.), dict.fromkeys(candidates, 0.)
        transitions, excluded = Counter(), 0
        for pair in pairs.values():
            small, wide = pair[1024], pair[10000]
            row = small["row"]
            if row["condition"] != condition:
                continue
            if (row["candidate_id"] != wide["row"]["candidate_id"]
                    or row["condition"] != wide["row"]["condition"]):
                raise ValueError("A pointer pair crosses candidates or retrieval conditions.")
            if (not row["window_comparison"]["nested"]
                    or not wide["row"]["window_comparison"]["nested"]
                    or small["unresolved"] or wide["unresolved"]):
                excluded += 1
                continue
            cid = row["candidate_id"]
            probability = row["conditional_pointer_inclusion_probability"]
            if not 0 < probability <= 1:
                raise ValueError("Invalid pointer inclusion probability.")
            w = weights[cid] / probability
            numerator[cid] += w * (int(wide["affirmative"]) - int(small["affirmative"]))
            denominator[cid] += w
            transitions[f"{small['label']} -> {wide['label']}"] += 1
        paired_windows[condition] = {"transitions": dict(transitions), "excluded_pairs": excluded}
        metrics[condition + "/wide_minus_narrow/assertion_change_on_resolved_nested_pairs"] = (
            numerator, denominator)

    def ratio(pair, ids):
        num, den = pair
        divisor = sum(den[c] for c in ids)
        return sum(num[c] for c in ids) / divisor if divisor else None

    rng, values = random.Random(seed), {k: [] for k in metrics}
    for _ in range(draws):
        chosen = [rng.choice(sorted(ids)) for _, ids in sorted(strata.items()) for _ in ids]
        for name, pair in metrics.items():
            values[name].append(ratio(pair, chosen))
    return {
        "status": "completed_semantic_detection_sensitivity",
        "cells": overview, "paired_windows": paired_windows, "draws": draws, "seed": seed,
        "results": {k: summarize(ratio(v, candidates), values[k]) for k, v in metrics.items()},
        "interpretation": [
            "Paired relation-stratified candidate resampling; all retrieval conditions and windows stay together.",
            "Inverse inclusion weights refer to the archived metadata candidate frame.",
            "Detection is at least one assertion in the sampled retrieved windows; zero is not corpus absence.",
            "Uncertainty upper values allow ambiguous or unreadable sampled windows to assert; they do not bound unseen corpus content.",
            "Pointer-level window changes require resolved annotations and verified nested windows.",
            "Intervals are descriptive and unadjusted. Every undefined draw is retained and prevents that interval.",
        ],
    }
