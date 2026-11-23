"""Frozen post hoc nuisance and incremental natural-study comparisons.

No language-model inference or retrieval is performed here. Model selection
delegates to the original validation-only weighted readout implementation.
"""
from statistics import NormalDist
import time

from analysis.natural_inference import summarize
from analysis.natural_models import impute_from_training, safe_auc
from analysis.refit_auc import REGULARIZATION, fit_selected_readout
from exposurelab.io import stable_seed

MODELS = ("base", "rlvr", "olmoe", "pythia")
METHODS = (
    "relation_only", "literal_counts_only", "availability_only",
    "relation_entity", "relation_entity_assertion",
    "relation_entity_availability", "relation_entity_availability_assertion",
)
INCREMENTS = {
    "assertion_increment": ("relation_entity_assertion", "relation_entity"),
    "availability_adjusted_assertion_increment": (
        "relation_entity_availability_assertion", "relation_entity_availability"),
}
SCOPES = ("full_test", "observed_context_test")
FAMILY_SIZE = len(MODELS) * len(SCOPES) * len(INCREMENTS)
SEED = 2026102817
DRAWS = 1000


def relation_scores(units, weights):
    """Weighted fitting-set prevalence; absent fitting relations use global rate."""
    import numpy as np
    labels = np.asarray([u["detected_affirmative_evidence"] for u in units])
    fitting = np.asarray([u["split"] == "train" for u in units]) & (weights > 0)
    if not fitting.any():
        raise ValueError("No positive fitting weight for relation baseline.")
    overall = float(np.average(labels[fitting], weights=weights[fitting]))
    rates, fallback = {}, []
    for relation in sorted({u["relation"] for u in units}):
        mask = fitting & np.asarray([u["relation"] == relation for u in units])
        rates[relation] = (float(np.average(labels[mask], weights=weights[mask]))
                           if mask.any() else overall)
        if not mask.any():
            fallback.append(relation)
    return np.asarray([rates[u["relation"]] for u in units]), {
        "rates": rates, "fallback_relations": fallback,
        "global_fitting_fraction": overall, "selection_candidates": [],
    }


def tabular_features(units, weights):
    """Only captured nuisance fields; affirmative counts never enter predictors."""
    import numpy as np
    splits = [u["split"] for u in units]
    relations = sorted({u["relation"] for u in units})
    counts, names, availability, indicators = [], [], [], []
    for u in units:
        row = []
        for name in ("subject_phrase", "object_phrase", "pair_proximity_count"):
            value = u["corpus_counts"].get(name)
            if value is not None and (isinstance(value, bool) or value < 0):
                raise ValueError("Invalid captured literal count.")
            row.append(np.log1p(value) if value is not None else np.nan)
        counts.append(row)
        subject_length = (u["subject_name_length"] if "subject_name_length" in u
                          else len(u["subject_name"]))
        object_length = (u["object_name_length"] if "object_name_length" in u
                         else len(u["target_name"]))
        names.append([subject_length, object_length,
                      int(u["ambiguous_primary_subject_name_within_frame"])])
        annotation = u["source_annotation_counts"]
        if any(annotation.get(k, 0) < 0 for k in ("retrieved_records", "annotation_inputs")):
            raise ValueError("Invalid captured availability count.")
        availability.append([np.log1p(annotation.get(k, 0))
                             for k in ("retrieved_records", "annotation_inputs")])
        indicators.append([float(u["relation"] == name) for name in relations[1:]])
    literal, literal_medians = impute_from_training(counts, splits, weights)
    available, availability_medians = impute_from_training(availability, splits, weights)
    nuisance = np.column_stack([indicators, literal, names]).astype(np.float32)
    return {
        "literal": literal,
        "availability": available,
        "relation_entity": nuisance,
        "relation_entity_availability": np.column_stack([nuisance, available]).astype(np.float32),
    }, {"literal_count_medians": literal_medians,
        "availability_medians": availability_medians, "relations": relations}


def evaluation_masks(units):
    import numpy as np
    test = np.asarray([u["split"] == "test" for u in units])
    observed = np.asarray([u["source_annotation_counts"].get("annotation_inputs", 0) > 0
                           for u in units])
    scopes = {"full_test": test, "observed_context_test": test & observed}
    return {
        **scopes,
        **{scope + "/relation:" + relation:
           mask & np.asarray([u["relation"] == relation for u in units])
           for scope, mask in scopes.items()
           for relation in sorted({u["relation"] for u in units})},
    }


def estimability(units, weights, mask):
    import numpy as np
    labels = np.asarray([u["detected_affirmative_evidence"] for u in units])
    selected = np.asarray(mask) & (weights > 0)
    positive, negative = selected & (labels == 1), selected & (labels == 0)
    def blocks(subset):
        return len({u["block_id"] for u, take in zip(units, subset) if take})
    supported = bool(positive.any() and negative.any())
    return {
        "status": "both_classes_present" if supported else "auc_undefined_one_or_zero_classes",
        "candidates": int(selected.sum()), "positive_candidates": int(positive.sum()),
        "negative_candidates": int(negative.sum()),
        "positive_weight": float(weights[positive].sum()),
        "negative_weight": float(weights[negative].sum()),
        "blocks": blocks(selected), "positive_blocks": blocks(positive),
        "negative_blocks": blocks(negative),
    }


def feature_variants(method, tabular, feature):
    """Four paired layers, never a Cartesian layer search."""
    import numpy as np
    if method == "literal_counts_only":
        return [("literal_counts", tabular["literal"])]
    if method == "availability_only":
        return [("availability", tabular["availability"])]
    key = ("relation_entity_availability" if "availability" in method
           else "relation_entity")
    include_assertion = method.endswith("_assertion")
    return [
        (f"layer_{layer}_position_0",
         np.column_stack(
             [tabular[key], np.asarray(feature["cue"][:, index], dtype=np.float32)]
             + ([np.asarray(feature["assertion"][:, index], dtype=np.float32)]
                if include_assertion else [])).astype(np.float32, copy=False))
        for index, layer in enumerate(feature["layers"])
    ]


def fit_panel(units, feature, *, weights=None, seed=SEED, include_scores=False):
    """Fit seven methods and evaluate every fixed mask on the same predictions."""
    import numpy as np
    started = time.monotonic()
    n = len(units)
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != (n,) or not np.isfinite(weights).all() or (weights < 0).any()
            or not n):
        raise ValueError("Invalid aligned nonnegative candidate weights.")
    labels = np.asarray([u["detected_affirmative_evidence"] for u in units])
    splits = np.asarray([u["split"] for u in units])
    if set(labels.tolist()) != {0, 1} or set(splits.tolist()) != {"train", "validation", "test"}:
        raise ValueError("Require the complete binary-outcome split frame.")
    if (len(feature["layers"]) != 4 or feature["layers"] != sorted(feature["layers"])
            or feature["cue"].shape[:2] != (n, 4)
            or feature["assertion"].shape != feature["cue"].shape):
        raise ValueError("Require four captured paired final-token depths.")
    masks = evaluation_masks(units)
    metrics, selection, failures, predictions, timings = {}, {}, {}, {}, {}
    try:
        tabular, imputation = tabular_features(units, weights)
    except Exception as error:
        tabular, imputation = None, {"error": repr(error)}
    fits = 0
    for method in METHODS:
        method_started = time.monotonic()
        scores = None
        try:
            if method == "relation_only":
                scores, selected = relation_scores(units, weights)
            else:
                if tabular is None:
                    raise ValueError("Fitting-set imputation unavailable.")
                variants = feature_variants(method, tabular, feature)
                fits += len(variants) * len(REGULARIZATION)
                selected, scores = fit_selected_readout(
                    variants, labels, splits, np.ones(n, dtype=bool), weights,
                    seed=stable_seed(seed, "natural_readout") % (2**32 - 1))
                del variants
            selection[method] = selected
            if include_scores:
                predictions[method] = scores.tolist()
        except Exception as error:
            failures[method] = repr(error)
        for scope, mask in masks.items():
            metrics[f"{scope}/auc/{method}"] = (
                safe_auc(labels, scores, weights, mask) if scores is not None else None)
        timings[method] = time.monotonic() - method_started
    for scope in masks:
        for name, (left, right) in INCREMENTS.items():
            a, b = metrics[f"{scope}/auc/{left}"], metrics[f"{scope}/auc/{right}"]
            metrics[f"{scope}/increment/{name}"] = (
                a - b if a is not None and b is not None else None)
    report = {
        "status": "complete" if not failures else "method_failures_preserved",
        "metrics": metrics, "selection": selection, "failures": failures,
        "estimability": {scope: estimability(units, weights, mask)
                         for scope, mask in masks.items()},
        "imputation": imputation, "model_fit_candidates": fits,
        "method_seconds": timings, "seconds": time.monotonic() - started,
    }
    if include_scores:
        report["scores"] = predictions
    return report


def summarize_metric(point, samples, *, primary=False):
    result = summarize(point, samples)
    if primary:
        result["comparison_family_size"] = FAMILY_SIZE
        result["bonferroni_normal_95"] = None
        if result["standard_error"] is not None:
            half = NormalDist().inv_cdf(1 - .05 / (2 * FAMILY_SIZE)) * result["standard_error"]
            result["bonferroni_normal_95"] = [point - half, point + half]
    return result
