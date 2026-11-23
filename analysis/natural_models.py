"""Matched natural readouts and held-out incremental evidence models."""
from collections import defaultdict

from analysis.auc_intervals import weighted_auc
from analysis.refit_auc import fit_selected_readout
from exposurelab.io import stable_seed

RIDGE_GRID = (.0001, .001, .01, .1, 1., 10., 100.)


def block_weights(units, rng):
    """Resample whole blocks within split; one multiplicity for all their rows."""
    import numpy as np
    groups = defaultdict(dict)
    for i, unit in enumerate(units):
        groups[unit["split"]].setdefault(unit["block_id"], []).append(i)
    owners = {}
    for split, blocks in groups.items():
        for block in blocks:
            if block in owners and owners[block] != split:
                raise ValueError("An entity block crosses a split.")
            owners[block] = split
    weights = np.zeros(len(units), dtype=float)
    for split, blocks in sorted(groups.items()):
        names = sorted(blocks)
        selected = rng.integers(0, len(names), size=len(names))
        counts = np.bincount(selected, minlength=len(names))
        for name, count in zip(names, counts):
            weights[blocks[name]] = count
    return weights


def covariates(units):
    import numpy as np
    relations = sorted({u["relation"] for u in units})
    names = ["log_subject_count", "log_object_count", "log_pair_count",
             "subject_name_length", "object_name_length", "name_ambiguity",
             "log_retrieved_records", "log_annotation_inputs",
             "subject_approx", "object_approx", "pair_approx"]
    names += ["relation:" + name for name in relations[1:]]
    rows, relation_evidence = [], []
    for unit in units:
        counts = unit["corpus_counts"]
        approx = unit["corpus_approximation"]
        annotations = unit["source_annotation_counts"]
        row = []
        for key in ("subject_phrase", "object_phrase", "pair_proximity_count"):
            value = counts.get(key)
            if value is not None and (isinstance(value, bool) or value < 0):
                raise ValueError("Invalid corpus count.")
            row.append(np.log1p(value) if value is not None else np.nan)
        row += [len(unit["subject_name"]), len(unit["target_name"]),
                int(unit["ambiguous_primary_subject_name_within_frame"]),
                np.log1p(annotations.get("retrieved_records", 0)),
                np.log1p(annotations.get("annotation_inputs", 0))]
        row += [float(approx[key]) if approx.get(key) is not None else np.nan
                for key in ("subject_phrase", "object_phrase", "pair_proximity_count")]
        row += [int(unit["relation"] == name) for name in relations[1:]]
        rows.append(row)
        relation_evidence.append(np.log1p(annotations.get("label:asserted", 0)))
    return np.asarray(rows, dtype=float), np.asarray(relation_evidence), names


def impute_from_training(matrix, splits, weights):
    """Weighted medians and missing indicators, fitted on training rows only."""
    import numpy as np
    x = np.asarray(matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (x.ndim != 2 or np.isinf(x).any() or weights.shape != (len(x),)
            or not np.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError("Covariates must be a matrix without infinities.")
    missing = np.isnan(x)
    result = x.copy()
    medians = []
    train = (np.asarray(splits) == "train") & (weights > 0)
    if not train.any():
        raise ValueError("Training imputation needs positive training weight.")
    for column in range(x.shape[1]):
        valid = train & ~missing[:, column]
        if not valid.any():
            median = 0.
        else:
            values, w = x[valid, column], weights[valid]
            order = np.argsort(values, kind="stable")
            values, w = values[order], w[order]
            cumulative = np.cumsum(w)
            half = w.sum() / 2
            index = int(np.searchsorted(cumulative, half, side="left"))
            median = values[index]
            if cumulative[index] == half and index + 1 < len(values):
                median = (median + values[index + 1]) / 2
        result[missing[:, column], column] = median
        medians.append(float(median))
    return np.column_stack([result, missing.astype(float)]), medians


def safe_auc(labels, scores, weights, mask):
    import numpy as np
    mask = np.asarray(mask) & (weights > 0)
    if set(np.asarray(labels)[mask]) != {0, 1}:
        return None
    return weighted_auc(np.asarray(labels)[mask].tolist(), np.asarray(scores)[mask].tolist(),
                        weights[mask].tolist())


def fit_readouts(units, feature, behavior=None, *, weights=None, include_controls=True,
                 include_relation_holdouts=True, seed=2026102817):
    """Refit all candidate layers/Cs with shared labels, weights and partitions."""
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    n = len(units)
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    labels = np.asarray([u["detected_affirmative_evidence"] for u in units])
    splits = np.asarray([u["split"] for u in units])
    test, usable = splits == "test", np.ones(n, dtype=bool)
    layers = feature["layers"]
    matrices = feature["matrices"]

    def layer_variants(family, position):
        return [(f"layer_{layer}_position_{position}", matrices[family, 0][:, i, position],
                 matrices[family, 1 if family == "assertion" else 0][:, i, position])
                for i, layer in enumerate(layers)]

    families = {
        "assertion_probe": layer_variants("assertion", 0),
        "likelihood": [("assertion_and_answer", feature["likelihood"][0], feature["likelihood"][1])],
    }
    if behavior is not None:
        families["calibrated_verbal"] = [("three_reports", behavior["verbal"][0], behavior["verbal"][1])]
    if include_controls:
        x, _, _ = covariates(units)
        x, _ = impute_from_training(x, splits, weights)
        lexical = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=1024,
                                   alternate_sign=False, norm=None).transform(
            [u["subject_name"] + "\n" + u["target_name"] for u in units]).toarray()
        families.update({
            "entity_cue_probe": layer_variants("cue", 0),
            "penultimate_position_probe": layer_variants("assertion", 1),
            "lexical": [("character_ngrams", lexical, lexical)],
            "counts_and_covariates": [("counts_and_covariates", x, x)],
        })
        if behavior is not None:
            families["verbal_plus_likelihood"] = [
                ("verbal_and_likelihood",
                 np.column_stack([behavior["verbal"][0], feature["likelihood"][0]]),
                 np.column_stack([behavior["verbal"][1], feature["likelihood"][1]]))]
    reports, metrics, predictions = {}, {}, {}
    fits = 0

    def selected(variants, target, allowed):
        nonlocal fits
        report, predicted, model = fit_selected_readout(
            [(v, a) for v, a, _ in variants], target, splits, allowed, weights,
            seed=stable_seed(seed, "natural_readout") % (2**32 - 1), return_estimator=True)
        fits += len(report["selection_candidates"])
        transfer = next(b for name, _, b in variants if name == report["selected_variant"])
        other = model.predict_proba(transfer)[:, 1]
        return report, predicted, other

    for name, variants in families.items():
        report, predicted, transferred = selected(variants, labels, usable)
        reports[name] = report
        predictions[name] = {"primary": predicted, "transfer": transferred}
        metrics["auc/" + name] = report["test_auc"]
        if name not in {"entity_cue_probe", "lexical", "counts_and_covariates"}:
            metrics["transfer_auc/" + name] = safe_auc(labels, transferred, weights, test)
    if include_controls:
        shuffled = labels.copy()
        rng = np.random.default_rng(stable_seed(seed, "shuffled_labels"))
        for split in ("train", "validation", "test"):
            indices = np.flatnonzero(splits == split)
            shuffled[indices] = rng.permutation(labels[indices])
        report, predicted, other = selected(families["assertion_probe"], shuffled, usable)
        reports["shuffled_label_probe"] = report
        metrics["auc/shuffled_label_probe"] = report["test_auc"]
        metrics["transfer_auc/shuffled_label_probe"] = safe_auc(shuffled, other, weights, test)
    if include_relation_holdouts:
        relations = np.asarray([u["relation"] for u in units])
        for relation in sorted(set(relations)):
            allowed = (relations != relation) | test
            report, predicted, other = selected(families["assertion_probe"], labels, allowed)
            reports["heldout_relation/" + relation] = report
            mask = test & (relations == relation)
            metrics["relation_holdout_auc/" + relation] = safe_auc(labels, predicted, weights, mask)
            metrics["relation_holdout_transfer_auc/" + relation] = safe_auc(labels, other, weights, mask)
    for name in ("calibrated_verbal", "likelihood", "verbal_plus_likelihood"):
        if name in families:
            metrics["auc_gap/probe_minus_" + name] = metrics["auc/assertion_probe"] - metrics["auc/" + name]
            metrics["transfer_auc_gap/probe_minus_" + name] = (
                metrics["transfer_auc/assertion_probe"] - metrics["transfer_auc/" + name])
    return {"metrics": metrics, "selection": reports, "model_fits": fits}, predictions


def fit_incremental_models(units, behavior, *, weights=None):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    n = len(units)
    weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    splits = np.asarray([u["split"] for u in units])
    x, evidence, names = covariates(units)
    x, medians = impute_from_training(x, splits, weights)
    masks = {s: (splits == s) & (weights > 0) for s in ("train", "validation", "test")}
    reports = {}

    def fit(matrix, y):
        scaler = StandardScaler().fit(matrix[masks["train"]], sample_weight=weights[masks["train"]])
        scaled = scaler.transform(matrix)
        best = None
        for alpha in RIDGE_GRID:
            model = Ridge(alpha=alpha, solver="cholesky").fit(
                scaled[masks["train"]], y[masks["train"]], sample_weight=weights[masks["train"]])
            pred = model.predict(scaled)
            score = float(np.average((pred[masks["validation"]] - y[masks["validation"]])**2,
                                     weights=weights[masks["validation"]]))
            if best is None or score < best[0]:
                best = (score, alpha, pred)
        return best

    for target in ("familiarity", "truth", "prospective"):
        y = np.asarray(behavior[target], dtype=float)
        left = fit(x, y)
        right = fit(np.column_stack([x, evidence]), y)
        test = masks["test"]
        base = float(np.average((left[2][test] - y[test])**2, weights=weights[test]))
        augmented = float(np.average((right[2][test] - y[test])**2, weights=weights[test]))
        reports[target] = {"baseline_test_mse": base, "augmented_test_mse": augmented,
                           "mse_improvement": base - augmented,
                           "baseline_alpha": left[1], "augmented_alpha": right[1]}
    return {"metrics": {target + "/" + key: value for target, r in reports.items()
                        for key, value in r.items() if key.endswith("mse") or key == "mse_improvement"},
            "models": reports, "covariate_names": names, "training_imputation_medians": medians,
            "model_fits": 6 * len(RIDGE_GRID)}
