"""Load main-study analysis inputs from independently audited output bytes."""
from pathlib import Path

from analysis.main_observations import collapse_checkpoint, predictive_panel
from analysis.main_secondary import unit_observations
from analysis.readout_diagnostic import load_activations
from exposurelab.io import digest, file_digest, read_json, read_jsonl


def checkpoint_proof(path, expected_sha256, checkpoint, protocol_sha256):
    path = Path(path)
    if file_digest(path) != expected_sha256:
        raise ValueError("Independent checkpoint audit bytes changed.")
    audit = read_json(path)
    assignments = {f"run-{i:02d}": i for i in range(6)}
    assignments["matched-control"] = 0
    if checkpoint not in assignments:
        raise ValueError("Expected one of the seven trained main checkpoints.")
    if (audit["status"] != "main_checkpoint_all_measurements_verified"
            or audit["checkpoint"] != checkpoint or audit["protocol_sha256"] != protocol_sha256
            or audit["likelihood_inputs"] != 89088
            or audit["retention_prompts"] != {"ifeval": 541, "ifbench": 300}
            or audit["behavioral_blocks"] != ["unit", "pairs", "counterfactual"]
            or audit["feature_audit"]["run"] != assignments[checkpoint]
            or audit["feature_audit"]["model"] != audit["model"]
            or not audit["model"].get("experiment_provenance_sha256")):
        raise ValueError("The complete audit, checkpoint assignment or model identity differs.")
    expected = {"unit", "counterfactual"}
    expected |= ({f"pairs/run-{i:02d}" for i in range(6)} if checkpoint == "matched-control"
                 else {f"pairs/{checkpoint}"})
    if set(audit["restored_blocks"]) != expected:
        raise ValueError("The audit does not cover the checkpoint's entire behavioral frame.")
    return audit


def feature_files(folder, proof, model):
    """Anchor completion, metadata, scores and both activation exports to the audit."""
    folder = Path(folder)
    if (proof["status"] != "feature_provenance_coverage_tokens_and_arrays_verified"
            or proof["model"] != model or proof["scores"] != 89088
            or file_digest(folder / "complete.json") != proof["complete_sha256"]
            or file_digest(folder / "scores.jsonl") != proof["scores_sha256"]):
        raise ValueError("Feature files no longer match the independent audit.")
    complete, metadata = read_json(folder / "complete.json"), read_json(folder / "metadata.json")
    if (complete["status"] != "complete" or complete["tasks"] != 89088
            or complete["metadata_sha256"] != digest(metadata)
            or complete["scores_sha256"] != proof["scores_sha256"]
            or metadata["model"] != model or metadata["run"] != proof["run"]
            or metadata["layers"] != [8, 16, 24, 32] or metadata["positions"] != [-1, -2]
            or set(complete["activation_exports_sha256"]) != {"assertions", "cue-only"}
            or set(proof["exports"]) != {"assertions", "cue-only"}):
        raise ValueError("Feature completion, model, assignment or layout changed.")
    for kind, count in (("assertions", 6144), ("cue-only", 3072)):
        child = folder / kind
        expected = proof["exports"][kind]
        record = read_json(child / "metadata.json")
        if (file_digest(child / "metadata.json") != complete["activation_exports_sha256"][kind]
                or record != {**metadata, "cue_only": kind == "cue-only",
                              "features_sha256": expected["features_sha256"],
                              "rows_sha256": expected["rows_sha256"]}
                or file_digest(child / "features.npz") != expected["features_sha256"]
                or file_digest(child / "rows.jsonl") != expected["rows_sha256"]
                or expected["shape"] != [count, 4, 2, 4096]):
            raise ValueError("An activation export changed or belongs to a different frame.")
    return metadata


def load_checkpoint(design, units, run, *, checkpoint, verification_file,
                    verification_sha256, protocol_sha256, task_paths, features):
    """Return a full assignment view; no fitting, selection or statistical decisions."""
    if (design.name != "confirmatory" or design.units != 3072 or design.runs != 6
            or len(units) != 3072 or run not in range(6)
            or (checkpoint != "matched-control" and checkpoint != f"run-{run:02d}")):
        raise ValueError("Require a complete main frame and the checkpoint's fixed assignment.")
    audit = checkpoint_proof(verification_file, verification_sha256, checkpoint, protocol_sha256)
    tasks, predictions = {}, {}
    block_names = {"unit": "unit", "pairs": f"pairs/run-{run:02d}", "counterfactual": "counterfactual"}
    for key, block in block_names.items():
        binding = audit["restored_blocks"][block]
        task_path, prediction_path = Path(task_paths[block]), Path(binding["path"])
        if (file_digest(task_path) != binding["tasks_sha256"]
                or file_digest(prediction_path) != binding["predictions_sha256"]):
            raise ValueError("Restored behavior or its frozen task block changed.")
        tasks[key], predictions[key] = list(read_jsonl(task_path)), list(read_jsonl(prediction_path))
        if len(tasks[key]) != len(predictions[key]) or len(tasks[key]) != binding["tasks"]:
            raise ValueError("Restored behavioral coverage differs from the audit.")
    metadata = feature_files(features, audit["feature_audit"], audit["model"])
    assertion_meta, assertions = load_activations(Path(features) / "assertions", units)
    cue_meta, cues = load_activations(Path(features) / "cue-only", units)
    if (assertion_meta["model"] != audit["model"] or cue_meta["model"] != audit["model"]
            or metadata["protocol_sha256"] != protocol_sha256):
        raise ValueError("Loaded features belong to another model or protocol.")
    collapsed = collapse_checkpoint(design, units, run, tasks, predictions)
    panel, transfer = predictive_panel(
        design, units, run, predictions["unit"], read_jsonl(Path(features) / "scores.jsonl"),
        assertions, metadata["layers"])
    secondary = unit_observations(design, units, run, tasks["unit"], predictions["unit"])
    return {
        "audit": audit, "collapsed": collapsed, "primary": panel, "transfer": transfer,
        "assertions": assertions, "cues": cues, "layers": metadata["layers"],
        "secondary_units": secondary,
        "binding": {"checkpoint": checkpoint, "assignment_view": run,
                    "model": audit["model"], "protocol_sha256": protocol_sha256,
                    "verification_file": str(verification_file),
                    "verification_sha256": verification_sha256,
                    "features": str(features),
                    "feature_completion_sha256": audit["feature_audit"]["complete_sha256"]},
    }
