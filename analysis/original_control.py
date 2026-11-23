"""Fit the frozen main study's original-checkpoint readout control on CPU.

Six assignment views share one original checkpoint. They are not six
independent trained models, and this command does not issue primary decisions.
"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time

from analysis import refit_auc
from analysis.auc_intervals import weighted_auc
from analysis.readout_diagnostic import load_activations
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, stable_seed, write_jsonl
from exposurelab.provenance import environment_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--verification-sha256", required=True)
    parser.add_argument("--readout-source-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.output.exists() or args.maximum_seconds <= 0:
        raise ValueError("Use a fresh output and a positive CPU time bound.")
    assert file_digest(args.protocol) == args.protocol_sha256
    protocol = read_json(args.protocol)
    assert protocol["status"] == "frozen" and protocol["units"] == 3072
    assert file_digest(args.design / "manifest.json") == protocol["design_sha256"]
    assert file_digest(Path(refit_auc.__file__)) == args.readout_source_sha256
    source_root = Path(__file__).resolve().parents[1]
    for name in ("exposurelab/__main__.py", "exposurelab/design.py",
                 "exposurelab/io.py", "exposurelab/metrics.py"):
        assert file_digest(source_root / name) == protocol["scientific_source"]["files"][name]
    assert file_digest(args.verification) == args.verification_sha256
    verified = read_json(args.verification)
    assert verified["status"] == "main_original_features_provenance_coverage_tokens_and_arrays_verified"
    assert verified["protocol_sha256"] == args.protocol_sha256
    assert file_digest(args.features / "complete.json") == verified["complete_sha256"]
    complete = read_json(args.features / "complete.json")
    metadata = read_json(args.features / "metadata.json")
    assert complete["metadata_sha256"] == digest(metadata)
    assert metadata["model"] == {"model": protocol["model"], "revision": protocol["revision"]}
    assert metadata["binding"] == protocol["likelihood_extraction"]
    design, units = load_design(args.design)
    assert design.name == "confirmatory" and design.units == 3072 and design.runs == 6
    import numpy as np

    meta, features = load_activations(args.features / "assertions", units)
    assert file_digest(args.features / "assertions/metadata.json") == complete["activation_exports_sha256"]["assertions"]
    assert meta["model"] == metadata["model"] and meta["cue_only"] is False
    assert meta["layers"] == [8, 16, 24, 32] and meta["positions"] == [-1, -2]
    assert set(features) == {0, 1}
    assert all(value.shape == (3072, 4, 2, 4096) and np.isfinite(value).all()
               for value in features.values())
    splits = np.asarray([unit.split for unit in units])
    assert {split: int((splits == split).sum()) for split in set(splits)} == protocol["splits"]
    variants = [(f"layer_{layer}_position_0", features[0][:, i, 0])
                for i, layer in enumerate(meta["layers"])]
    seed = stable_seed(protocol["primary_analysis"]["seed_namespace"], "original_checkpoint_controls") % (2**32)
    args.output.mkdir()
    started = time.monotonic()
    state = {"status": "fitting_original_checkpoint_controls", "pid": os.getpid(),
             "completed_assignments": [], "started_at": datetime.now(timezone.utc).isoformat()}

    def save():
        state.update(elapsed_seconds=time.monotonic() - started,
                     updated_at=datetime.now(timezone.utc).isoformat())
        atomic_json(args.output / "state.json", state)

    reports, score_hashes = {}, {}
    save()
    try:
        for run in range(6):
            if time.monotonic() - started > args.maximum_seconds:
                raise TimeoutError("Original-control CPU work exceeded its bound; preserve the incomplete result.")
            assignments = [assigned_cell(design, unit, run) for unit in units]
            labels = np.asarray([int(fact == design.fact_doses[-1]) for _, fact in assignments])
            usable = np.asarray([fact != 0 for _, fact in assignments])
            test = (splits == "test") & usable
            run_started = time.monotonic()
            report, scores, estimator = refit_auc.fit_selected_readout(
                variants, labels, splits, usable, np.ones(len(units)),
                regularization=refit_auc.REGULARIZATION, seed=seed, return_estimator=True)
            layer = int(report["selected_variant"].split("_")[1])
            transferred = estimator.predict_proba(features[1][:, meta["layers"].index(layer), 0])[:, 1]
            assert np.isfinite(scores).all() and np.isfinite(transferred).all()
            report["wording_transfer_test_auc"] = weighted_auc(
                labels[test].tolist(), transferred[test].tolist(), np.ones(int(test.sum())).tolist())
            report["by_entity_dose"] = {}
            for dose in design.entity_doses:
                selected = test & np.asarray([entity == dose for entity, _ in assignments])
                report["by_entity_dose"][str(dose)] = weighted_auc(
                    labels[selected].tolist(), scores[selected].tolist(),
                    np.ones(int(selected.sum())).tolist())
            report["seconds"] = time.monotonic() - run_started
            assert report["split_weight"] == {"train": 512.0, "validation": 512.0, "test": 1024.0}
            path = args.output / f"assignment-{run:02d}-scores.jsonl"
            write_jsonl(path, (
                {"unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                 "assignment": run, "entity_dose": assignments[i][0], "fact_dose": assignments[i][1],
                 "usable": bool(usable[i]), "label": int(labels[i]) if usable[i] else None,
                 "original_probe_score": float(scores[i]), "wording_transfer_score": float(transferred[i])}
                for i, unit in enumerate(units)))
            score_hashes[str(run)] = file_digest(path)
            reports[str(run)] = report
            atomic_json(args.output / f"assignment-{run:02d}-report.json", report)
            state["completed_assignments"].append(run)
            save()
        result = {
            "status": "six_assignment_views_of_one_original_checkpoint_complete",
            "independent_checkpoints": 1, "model": metadata["model"],
            "protocol_sha256": args.protocol_sha256, "verification_sha256": args.verification_sha256,
            "readout_source_sha256": args.readout_source_sha256,
            "worker_sha256": file_digest(Path(__file__)), "seed": seed,
            "regularization": list(refit_auc.REGULARIZATION),
            "environment": environment_record(), "reports": reports, "scores_sha256": score_hashes,
            "elapsed_seconds": time.monotonic() - started,
            "scope": "Secondary original-checkpoint control and actual-geometry CPU timing. "
                     "No primary H1/H2 decision or inference over six independent original models.",
        }
        atomic_json(args.output / "report.json", result)
        atomic_json(args.output / "complete.json", {
            "status": result["status"], "report_sha256": file_digest(args.output / "report.json"),
            "scores_sha256": score_hashes,
        })
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="stopped_before_completion", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
