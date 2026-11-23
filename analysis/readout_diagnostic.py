"""Pilot readouts with matched supervision, unit-level scoring, and controls.

Fit on wording 0 and select hyperparameters on validation units only. Wording 1
is a transfer check using the same fitted model. Every family receives exactly
the same training labels. This module never processes confirmatory units.
"""

import argparse
from pathlib import Path
import warnings

from analysis.pilot_report import verify_predictions
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.metrics import auc

REGULARIZATION = (.0001, .001, .01, .1, 1, 10)


def select_readout(variants, labels, splits, usable, test_mask=None):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    masks = {split: (splits == split) & usable for split in ("train", "validation", "test")}
    if test_mask is not None:
        masks["test"] &= test_mask
    for split, mask in masks.items():
        if set(labels[mask]) != {0, 1}:
            raise ValueError(f"Both labels are required on {split}.")
    best, candidates = None, []
    for name, x, transferred in variants:
        if x.shape != transferred.shape or not np.isfinite(x).all() or not np.isfinite(transferred).all():
            raise ValueError("Invalid aligned readout features.")
        for c in REGULARIZATION:
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, solver="liblinear", dual=True, max_iter=4000,
                                   tol=1e-6, random_state=20261026),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x[masks["train"]], labels[masks["train"]])
            validation = model.predict_proba(x[masks["validation"]])[:, 1]
            score = auc(labels[masks["validation"]].tolist(), validation.tolist())
            candidates.append({"variant": name, "C": c, "validation_auc": score})
            if best is None or score > best[0]:
                best = (score, name, c, model, x, transferred)
    validation, name, c, model, x, transferred = best
    predicted = model.predict_proba(x)[:, 1]
    transfer = model.predict_proba(transferred)[:, 1]
    test = masks["test"]
    return {
        "selected_variant": name, "C": c, "validation_auc": validation,
        "test_auc": auc(labels[test].tolist(), predicted[test].tolist()),
        "wording_transfer_test_auc": auc(labels[test].tolist(), transfer[test].tolist()),
        "train_units": int(masks["train"].sum()), "validation_units": int(masks["validation"].sum()),
        "test_units": int(test.sum()), "selection_candidates": candidates,
    }, predicted, transfer


def load_activations(folder, units):
    import numpy as np
    meta = read_json(folder / "metadata.json")
    if (file_digest(folder / "features.npz") != meta["features_sha256"] or
            file_digest(folder / "rows.jsonl") != meta["rows_sha256"]):
        raise ValueError("Activation export checksums differ.")
    rows = list(read_jsonl(folder / "rows.jsonl"))
    with np.load(folder / "features.npz", allow_pickle=False) as source:
        features = source["features"].astype(np.float32)
    expected_templates = [0] if meta["cue_only"] else [0, 1]
    by_key = {}
    unit_map = {unit.unit_id: unit for unit in units}
    for i, row in enumerate(rows):
        key = (row["unit_id"], row["template"])
        if key in by_key:
            raise ValueError("Repeated activation rows would duplicate units.")
        unit = unit_map.get(row["unit_id"])
        if unit is None or row["split"] != unit.split or row["relation"] != unit.relation:
            raise ValueError("Activation unit, relation, or split differs from the frozen design.")
        by_key[key] = i
    expected = {(unit.unit_id, template) for unit in units for template in expected_templates}
    if set(by_key) != expected or len(features) != len(rows):
        raise ValueError("Activation coverage does not match the pilot units.")
    values = {template: np.stack([features[by_key[unit.unit_id, template]] for unit in units])
              for template in expected_templates}
    return meta, values


def scalar_features(predictions, likelihoods, units):
    import numpy as np
    verbal, likelihood = {}, {}
    for row in predictions:
        if row["task"] != "exposure":
            continue
        wording = int(row["task_id"].rsplit(":w", 1)[1])
        key = (row["unit_id"], row["template"], wording)
        if key in verbal or row["expected_score"] is None:
            raise ValueError("Missing or duplicated familiarity observation.")
        verbal[key] = row["expected_score"]
    for row in likelihoods:
        if row["is_target"] and row["family"] in ("heldout_assertion", "answer_likelihood"):
            key = (row["unit_id"], row["family"], row["template"])
            if key in likelihood:
                raise ValueError("Duplicated target likelihood.")
            likelihood[key] = [row["log_probability"], row["mean_log_probability"]]
    v, lp = {}, {}
    for template in (0, 1):
        v[template] = np.asarray([[verbal[unit.unit_id, template, wording] for wording in range(3)]
                                  for unit in units])
        lp[template] = np.asarray([
            likelihood[unit.unit_id, "heldout_assertion", template] +
            likelihood[unit.unit_id, "answer_likelihood", 0] for unit in units])
    return v, lp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--original-diagnostics", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design, units = load_design(args.design)
    if design.units != 192 or any(not unit.unit_id.startswith("pilot:") for unit in units):
        raise SystemExit("Readout diagnostics are restricted to pilot units.")
    if args.output.exists():
        raise SystemExit("Use a fresh readout output directory.")
    import numpy as np
    from sklearn.feature_extraction.text import HashingVectorizer
    completion = read_json(args.diagnostics / "complete.json")
    metadata = read_json(args.diagnostics / "metadata.json")
    if (completion["status"] != "complete" or completion["metadata_sha256"] != digest(metadata) or
            completion["scores_sha256"] != file_digest(args.diagnostics / "scores.jsonl") or
            metadata["run"] != args.run):
        raise SystemExit("Completed likelihood/activation provenance differs.")
    original_completion = read_json(args.original_diagnostics / "complete.json")
    original_metadata = read_json(args.original_diagnostics / "metadata.json")
    if (original_completion["status"] != "complete" or
            original_completion["metadata_sha256"] != digest(original_metadata) or
            "revision" not in original_metadata["model"]):
        raise SystemExit("The original-checkpoint control must be complete and immutable.")
    for root, complete in ((args.diagnostics, completion),
                           (args.original_diagnostics, original_completion)):
        for name, expected_hash in complete["activation_exports_sha256"].items():
            if file_digest(root / name / "metadata.json") != expected_hash:
                raise ValueError("Activation metadata changed after diagnostic completion.")
    meta, features = load_activations(args.diagnostics / "assertions", units)
    cue_meta, cue = load_activations(args.diagnostics / "cue-only", units)
    original_meta, original = load_activations(args.original_diagnostics / "assertions", units)
    if (meta["model"] != metadata["model"] or cue_meta["model"] != metadata["model"] or
            original_meta["model"] != original_metadata["model"] or
            original_meta["layers"] != meta["layers"]):
        raise ValueError("Activation model identities or layers differ.")
    predictions = verify_predictions(args.evaluations, args.tasks, metadata["model"])
    verbal, likelihood = scalar_features(predictions, read_jsonl(args.diagnostics / "scores.jsonl"), units)
    cells = [assigned_cell(design, unit, args.run) for unit in units]
    labels = np.asarray([int(f == design.fact_doses[-1]) for _, f in cells])
    usable = np.asarray([f != 0 for _, f in cells])
    splits = np.asarray([unit.split for unit in units])
    relations = np.asarray([unit.relation for unit in units])
    lexical = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=1024,
                               alternate_sign=False, norm=None).transform(
        [f"{unit.subject}\n{unit.target}" for unit in units]).toarray()
    counts = np.asarray([[np.log1p(m), np.log1p(design.pair_dose)] for m, _ in cells])
    def layers(values, position):
        transferred = values[1] if 1 in values else values[0]
        return [(f"layer_{layer}_position_{position}", values[0][:, i, position],
                 transferred[:, i, position]) for i, layer in enumerate(meta["layers"])]
    families = {
        "assertion_probe": layers(features, 0),
        "entity_cue_probe": layers(cue, 0),
        "original_checkpoint_probe": layers(original, 0),
        "calibrated_verbal": [("three_reports", verbal[0], verbal[1])],
        "likelihood": [("answer_and_assertion", likelihood[0], likelihood[1])],
        "verbal_plus_likelihood": [
            ("reports_and_likelihood", np.concatenate([verbal[0], likelihood[0]], axis=1),
             np.concatenate([verbal[1], likelihood[1]], axis=1))],
        "lexical": [("character_ngrams", lexical, lexical)],
        "counts": [("entity_and_pair_counts", counts, counts)],
        "penultimate_position_probe": layers(features, 1),
    }
    reports, scores, transfers = {}, {}, {}
    for family, variants in families.items():
        reports[family], scores[family], transfers[family] = select_readout(
            variants, labels, splits, usable)
    # One deterministic negative-control permutation, shared by both wordings,
    # stratified by split and entity dose. It is a diagnostic, not a p-value.
    rng = np.random.default_rng(20261026 + args.run)
    shuffled = labels.copy()
    for split in ("train", "validation", "test"):
        for m in design.entity_doses:
            indices = np.flatnonzero(usable & (splits == split) &
                                     np.asarray([cell[0] == m for cell in cells]))
            shuffled[indices] = rng.permutation(labels[indices])
    reports["shuffled_label_probe"], scores["shuffled_label_probe"], transfers["shuffled_label_probe"] = \
        select_readout(families["assertion_probe"], shuffled, splits, usable)
    relation_reports, relation_scores = {}, {}
    for relation in sorted(set(relations)):
        allowed = usable & ((relations != relation) | (splits == "test"))
        relation_reports[relation], relation_scores[relation], _ = select_readout(
            families["assertion_probe"], labels, splits, allowed, test_mask=relations == relation)
    test = usable & (splits == "test")
    within_entity = {}
    for m in design.entity_doses:
        mask = test & np.asarray([cell[0] == m for cell in cells])
        within_entity[str(m)] = {
            family: auc(labels[mask].tolist(), predicted[mask].tolist())
            for family, predicted in scores.items() if family != "shuffled_label_probe"}
    args.output.mkdir(parents=True)
    atomic_json(args.output / "report.json", {
        "status": "pilot_readout_point_estimates", "model": metadata["model"], "run": args.run,
        "families": reports, "within_entity": within_entity, "relation_holdouts": relation_reports,
        "probe_minus_verbal_auc": reports["assertion_probe"]["test_auc"] -
                                  reports["calibrated_verbal"]["test_auc"],
        "source_sha256": file_digest(Path(__file__)),
        "diagnostics_complete_sha256": file_digest(args.diagnostics / "complete.json"),
        "original_complete_sha256": file_digest(args.original_diagnostics / "complete.json"),
        "evaluation_complete_sha256": file_digest(args.evaluations / "complete.json"),
        "tasks_sha256": file_digest(args.tasks),
        "interpretation": [
            "Every row is one unit; templates do not increase sample size.",
            "Wording 0 fits and selects models; wording 1 uses the same model without retuning.",
            "Original-checkpoint labels are counterfactual additional doses for a negative control.",
            "Cue/count/lexical controls receive the same labeled units and split boundaries.",
            "One shuffled-label fit is a pipeline check, not a calibrated permutation test.",
            "Run/unit AUC uncertainty and power remain required; no H2 conclusion is authorized.",
        ],
    })
    write_jsonl(args.output / "test-scores.jsonl", (
        {"unit_id": unit.unit_id, "relation": unit.relation, "base_cell": unit.base_cell,
         "run": args.run, "entity_dose": cells[i][0], "fact_dose": cells[i][1],
         "label": int(labels[i]), "shuffled_label": int(shuffled[i]),
         "scores": {family: float(value[i]) for family, value in scores.items()},
         "wording_transfer_scores": {family: float(value[i]) for family, value in transfers.items()},
         "relation_holdout_score": float(relation_scores[unit.relation][i])}
        for i, unit in enumerate(units) if test[i]
    ))
    atomic_json(args.output / "complete.json", {
        "status": "complete", "report_sha256": file_digest(args.output / "report.json"),
        "test_scores_sha256": file_digest(args.output / "test-scores.jsonl"),
    })
    print("Pilot probe/report AUC gap:", reports["assertion_probe"]["test_auc"] -
          reports["calibrated_verbal"]["test_auc"], "; clustered uncertainty pending.")


if __name__ == "__main__":
    main()
