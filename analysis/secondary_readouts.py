"""Fixed readout controls, wording transfer and supervision-sensitivity diagnostics."""

from collections import defaultdict
from pathlib import Path
import time

from analysis import refit_auc
from analysis.auc_intervals import weighted_auc
from analysis.main_inference import analysis_seed
from exposurelab.design import assigned_cell
from exposurelab.io import file_digest, stable_seed


def training_subset_weights(units, fraction):
    """Nested, label-independent training subsets within relation/base-cell strata."""
    import numpy as np
    if fraction not in (.25, .5, 1.):
        raise ValueError("Use the fixed quarter, half and full training-size grid.")
    weights = np.ones(len(units), dtype=float)
    groups = defaultdict(list)
    for index, unit in enumerate(units):
        if unit.split == "train":
            weights[index] = 0
            groups[unit.relation, unit.base_cell].append(index)
    for indices in groups.values():
        ordered = sorted(indices, key=lambda i: (
            stable_seed("main-study-v1-20261027", "secondary_training_subset", units[i].unit_id),
            units[i].unit_id))
        selected = ordered[:max(1, round(len(ordered) * fraction))]
        weights[selected] = 1
    return weights


def run_controls(design, units, run, primary, transfer, assertions, cues, original, layers,
                 *, maximum_seconds=3600):
    """Use the unchanged selector and primary seed, with no test-based retuning."""
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    from threadpoolctl import threadpool_limits

    if (layers != [8, 16, 24, 32] or primary["unit_ids"] != [u.unit_id for u in units]
            or set(assertions) != {0, 1} or set(original) != {0, 1} or set(cues) != {0}
            or maximum_seconds <= 0):
        raise ValueError("The exact aligned checkpoint and original feature frames are required.")
    for collection in (assertions, cues, original):
        for values in collection.values():
            if (values.ndim != 4 or values.shape[:3] != (len(units), 4, 2)
                    or values.shape[3] <= 0 or not np.isfinite(values).all()):
                raise ValueError("Invalid aligned control feature geometry.")
    cells = [assigned_cell(design, unit, run) for unit in units]
    labels, splits, usable = primary["labels"], primary["splits"], primary["usable"]
    if (labels.tolist() != [int(fact == 16) for _, fact in cells]
            or usable.tolist() != [fact != 0 for _, fact in cells]
            or splits.tolist() != [unit.split for unit in units]):
        raise ValueError("Control supervision differs from the primary assignment.")
    test = (splits == "test") & usable
    seed = analysis_seed("h2_primary_refit")
    started = time.monotonic()
    families = {
        name: [(variant, matrix, transfer[name][variant]) for variant, matrix in values]
        for name, values in primary["methods"].items()
    }

    def layer_variants(values, position):
        second = values[1] if 1 in values else values[0]
        return [(f"layer_{layer}_position_{position}", values[0][:, index, position],
                 second[:, index, position]) for index, layer in enumerate(layers)]

    lexical = HashingVectorizer(
        analyzer="char", ngram_range=(3, 5), n_features=1024, alternate_sign=False,
        norm=None).transform([f"{unit.subject}\n{unit.target}" for unit in units]).toarray()
    counts = np.asarray([[np.log1p(entity), np.log1p(design.pair_dose)] for entity, _ in cells])
    verbal = families["calibrated_verbal"][0]
    likelihood = families["likelihood"][0]
    families.update({
        "entity_cue_probe": layer_variants(cues, 0),
        "original_checkpoint_probe": layer_variants(original, 0),
        "penultimate_position_probe": layer_variants(assertions, 1),
        "lexical": [("character_ngrams", lexical, lexical)],
        "counts": [("nominal_entity_and_pair_doses", counts, counts)],
        "verbal_plus_likelihood": [
            ("reports_and_likelihood", np.concatenate([verbal[1], likelihood[1]], axis=1),
             np.concatenate([verbal[2], likelihood[2]], axis=1))],
    })
    reports, scores, transferred_scores = {}, {}, {}
    fits = 0

    def fit(variants, target, allowed, weights, *, fit_seed=None):
        nonlocal fits
        if time.monotonic() - started > maximum_seconds:
            raise TimeoutError("Secondary readout CPU time bound reached; preserve incomplete work.")
        report, predicted, estimator = refit_auc.fit_selected_readout(
            [(name, matrix) for name, matrix, _ in variants], target, splits, allowed, weights,
            seed=seed if fit_seed is None else fit_seed,
            regularization=refit_auc.REGULARIZATION, return_estimator=True)
        report["fit_seed"] = seed if fit_seed is None else fit_seed
        fits += len(report["selection_candidates"])
        matrix = next(other for name, _, other in variants if name == report["selected_variant"])
        transferred = estimator.predict_proba(matrix)[:, 1]
        if not np.isfinite(predicted).all() or not np.isfinite(transferred).all():
            raise ValueError("Nonfinite control scores.")
        return report, predicted, transferred

    def auc_at(target, values, mask):
        return weighted_auc(target[mask].tolist(), values[mask].tolist(), np.ones(int(mask.sum())).tolist())

    with threadpool_limits(limits=1):
        for name, variants in families.items():
            report, predicted, other = fit(
                variants, labels, usable, np.ones(len(units)),
                fit_seed=analysis_seed("original_checkpoint_controls")
                if name == "original_checkpoint_probe" else seed)
            # A cue/count/lexical input has no second assertion wording.
            report["wording_transfer_test_auc"] = (
                auc_at(labels, other, test) if name not in {"entity_cue_probe", "counts", "lexical"} else None)
            report["by_entity_dose"] = {
                str(dose): auc_at(labels, predicted, test & np.asarray([cell[0] == dose for cell in cells]))
                for dose in design.entity_doses
            }
            reports[name], scores[name], transferred_scores[name] = report, predicted, other
        shuffled = labels.copy()
        shuffle_seed = analysis_seed(f"secondary_shuffled_labels_run_{run:02d}")
        rng = np.random.default_rng(shuffle_seed)
        for split in ("train", "validation", "test"):
            for entity in design.entity_doses:
                indices = np.flatnonzero(
                    usable & (splits == split) & np.asarray([cell[0] == entity for cell in cells]))
                shuffled[indices] = rng.permutation(labels[indices])
        report, predicted, other = fit(families["assertion_probe"], shuffled, usable, np.ones(len(units)))
        report.update(shuffle_seed=shuffle_seed, wording_transfer_test_auc=auc_at(shuffled, other, test))
        reports["shuffled_label_probe"], scores["shuffled_label_probe"] = report, predicted
        transferred_scores["shuffled_label_probe"] = other
        relation_results = {}
        relations = np.asarray([unit.relation for unit in units])
        for relation in sorted(set(relations)):
            allowed = usable & ((relations != relation) | (splits == "test"))
            report, predicted, other = fit(families["assertion_probe"], labels, allowed, np.ones(len(units)))
            heldout = test & (relations == relation)
            relation_results[str(relation)] = {
                "selection": report, "heldout_test_units": int(heldout.sum()),
                "heldout_test_auc": auc_at(labels, predicted, heldout),
                "heldout_wording_transfer_auc": auc_at(labels, other, heldout),
            }
        sensitivity = {}
        for fraction in (.25, .5, 1.):
            weights = training_subset_weights(units, fraction)
            if fraction == 1.:
                report = reports["assertion_probe"]
            else:
                report, _, _ = fit(families["assertion_probe"], labels, usable, weights)
            sensitivity[str(fraction)] = {
                "selection": report,
                "selected_training_bundles": [
                    unit.unit_id for index, unit in enumerate(units)
                    if unit.split == "train" and weights[index] > 0],
                "effective_nonzero_dose_training_units": int(
                    ((splits == "train") & usable & (weights > 0)).sum()),
            }
    return {
        "status": "secondary_readout_point_controls_complete_uncertainty_separate",
        "run": run, "families": reports, "relation_holdouts": relation_results,
        "training_size_sensitivity": sensitivity, "model_fits": fits,
        "fit_seed": seed, "readout_source_sha256": file_digest(Path(refit_auc.__file__)),
        "worker_sha256": file_digest(Path(__file__)), "seconds": time.monotonic() - started,
        "interpretation": [
            "All methods use the same nonzero-dose labels and training/validation/test split.",
            "Wording 1 is evaluated with the wording-0 fit without reselection.",
            "Original-checkpoint views remain one checkpoint; shuffled-label results are a diagnostic, not a permutation p-value.",
            "The count baseline uses nominal design doses, not unverified literal presentation counts.",
            "Held-out relation training and validation exclude that relation; its test units remain separate.",
            "Quarter/half/full training subsets are nested within relation/base-cell strata and do not use labels.",
            "These secondary point controls do not replace the complete primary bootstrap or its six-test family.",
        ],
    }, scores, transferred_scores
