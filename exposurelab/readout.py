"""Fit linear dose readouts with validation-only model selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from .io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from .metrics import auc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit("Use a fresh readout destination.")
    metadata = read_json(args.features / "metadata.json")
    for filename, key in (("features.npz", "features_sha256"), ("rows.jsonl", "rows_sha256")):
        if file_digest(args.features / filename) != metadata[key]:
            raise SystemExit("Feature provenance mismatch.")
    rows = list(read_jsonl(args.features / "rows.jsonl"))
    with np.load(args.features / "features.npz", allow_pickle=False) as archive:
        features = archive["features"].astype(np.float32)
    if len(features) != len(rows) or not np.isfinite(features).all():
        raise SystemExit("Invalid feature matrix.")
    units_to_split = {}
    for row in rows:
        if units_to_split.setdefault(row["unit_id"], row["split"]) != row["split"]:
            raise SystemExit("Entity leakage across probe splits.")
    doses = sorted({row["fact_dose"] for row in rows} - {0})
    if len(doses) != 2:
        raise SystemExit("Primary probe requires exactly two nonzero fact doses.")
    usable = np.array([row["fact_dose"] in doses for row in rows])
    labels = np.array([int(row["fact_dose"] == doses[-1]) for row in rows])
    subsets = {split: np.array([row["split"] == split for row in rows]) & usable
               for split in ("train", "validation", "test")}
    for split, index in subsets.items():
        if set(labels[index]) != {0, 1}:
            raise SystemExit(f"{split} needs both dose classes.")

    def select_model(feature_variants):
        best = None
        candidates = []
        for name, x in feature_variants:
            for c in (.0001, .001, .01, .1, 1, 10):
                pipeline = make_pipeline(StandardScaler(),
                                         LogisticRegression(C=c, max_iter=3000, random_state=0))
                pipeline.fit(x[subsets["train"]], labels[subsets["train"]])
                probabilities = pipeline.predict_proba(x[subsets["validation"]])[:, 1]
                value = auc(labels[subsets["validation"]].tolist(), probabilities.tolist())
                candidates.append({"variant": name, "C": c, "validation_auc": value})
                # Fixed tie break: first layer/strongest regularization encountered.
                if best is None or value > best[0]:
                    best = (value, name, c, pipeline, x)
        value, name, c, pipeline, x = best
        predictions = pipeline.predict_proba(x)[:, 1]
        test = subsets["test"]
        return predictions, {
            "selected_variant": name, "C": c, "validation_auc": value,
            "test_auc": auc(labels[test].tolist(), predictions[test].tolist()),
            "selection_candidates": candidates,
        }

    # Primary position is -1; the second position is reserved for robustness.
    probe_scores, probe = select_model(
        [(f"layer_{layer}_position_minus1", features[:, i, 0, :])
         for i, layer in enumerate(metadata["layers"])])
    verbal = None
    verbal_scores = None
    if args.predictions:
        scores = {}
        for folder in args.predictions:
            pred_metadata = read_json(folder / "metadata.json")
            complete = read_json(folder / "complete.json")
            if pred_metadata["model"] != metadata["model"]:
                raise SystemExit("Probe and verbal predictions must come from the same checkpoint.")
            path = folder / "predictions.jsonl"
            if complete["status"] != "complete" or complete["predictions_sha256"] != file_digest(path):
                raise SystemExit("Verbal predictions have not completed with valid provenance.")
            for row in read_jsonl(path):
                if row["task"] == "exposure":
                    key = (row["unit_id"], row["template"], row["task_id"].rsplit(":w", 1)[-1])
                    if key in scores:
                        raise SystemExit("Duplicate verbal observation across supplied shards.")
                    scores[key] = row["expected_score"]
        values = []
        for row in rows:
            keys = [(row["unit_id"], row["template"], str(i)) for i in range(3)]
            if any(key not in scores or scores[key] is None for key in keys):
                raise SystemExit("Missing verbal scores for matched supervised comparison.")
            values.append([scores[key] for key in keys])
        verbal_scores, verbal = select_model([("three_prompt_scores", np.asarray(values))])
    test = subsets["test"]
    by_entity = {}
    for dose in sorted({row["entity_dose"] for row in rows}):
        index = test & np.array([row["entity_dose"] == dose for row in rows])
        by_entity[str(dose)] = {"probe_auc": auc(labels[index].tolist(), probe_scores[index].tolist())}
        if verbal_scores is not None:
            by_entity[str(dose)]["verbal_auc"] = auc(labels[index].tolist(), verbal_scores[index].tolist())
    report = {
        "status": "point_estimates_only", "model": metadata["model"], "run": metadata["run"],
        "nonzero_doses": doses, "probe": probe, "calibrated_verbal": verbal,
        "by_entity_dose": by_entity, "cue_only": metadata["cue_only"],
        "auc_gap": probe["test_auc"] - verbal["test_auc"] if verbal else None,
        "test_units": len({row["unit_id"] for row, selected in zip(rows, test) if selected}),
        "inference_limits": [
            "No H1/H2 conclusion without run/unit uncertainty and the required negative controls.",
            "Template rows repeat the same unit; row count is not independent sample size.",
            "Additional likelihood, lexical, shuffled-label, relation-holdout and wording controls remain required.",
        ],
    }
    args.output.mkdir(parents=True)
    atomic_json(args.output / "report.json", report)
    write_jsonl(args.output / "test-scores.jsonl", (
        {**row, "label": int(labels[i]), "probe_score": float(probe_scores[i]),
         "verbal_score": float(verbal_scores[i]) if verbal_scores is not None else None}
        for i, row in enumerate(rows) if test[i]
    ))
    print(f"Probe held-out AUC: {probe['test_auc']:.4f}; uncertainty not yet estimated.")


if __name__ == "__main__":
    main()
