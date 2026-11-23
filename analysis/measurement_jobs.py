"""Materialize a checkpoint's frozen canonical calls without changing row bytes."""

import hashlib
import json
import os
from pathlib import Path

from exposurelab.io import atomic_json, file_digest, read_json


def materialize_job(dispatch_folder, job, output, protocol_sha256):
    dispatch_folder, output = Path(dispatch_folder), Path(output)
    manifest_path = dispatch_folder / "complete.json"
    dispatch = read_json(manifest_path)
    if dispatch["protocol_sha256"] != protocol_sha256 or job not in dispatch["jobs"]:
        raise ValueError("Unknown checkpoint job or different frozen protocol.")
    spec = dispatch["jobs"][job]
    selection_path = dispatch_folder / spec["selection"]
    if file_digest(selection_path) != spec["selection_sha256"]:
        raise ValueError("Checkpoint call selection changed.")
    selected = read_json(selection_path)["canonical_task_ids"]
    if len(selected) != len(set(selected)) or len(selected) != spec["distinct_model_calls"]:
        raise ValueError("Checkpoint selection contains repeated or missing calls.")
    if output.exists():
        raise ValueError("Preserve the existing materialization; use a fresh directory.")
    output.mkdir()
    source_hash, target_hash = hashlib.sha256(), hashlib.sha256()
    selected_set = set(selected)
    observed, total = [], 0
    temporary = output / "tasks.partial.jsonl"
    with (dispatch_folder / "canonical-tasks.jsonl").open("rb") as source, temporary.open("xb") as target:
        for raw in source:
            source_hash.update(raw)
            row = json.loads(raw)
            total += 1
            if row["task_id"] in selected_set:
                if not raw.endswith(b"\n"):
                    raise ValueError("The canonical task file has an unterminated record.")
                # Copy bytes, including option-map order, instead of reserializing.
                target.write(raw)
                target_hash.update(raw)
                observed.append(row["task_id"])
        target.flush()
        os.fsync(target.fileno())
    if (source_hash.hexdigest() != dispatch["canonical_tasks_sha256"]
            or total != dispatch["canonical_calls_across_all_blocks"]
            or observed != selected):
        raise ValueError("Canonical contents or ordered checkpoint coverage changed.")
    os.replace(temporary, output / "tasks.jsonl")
    result = {
        "status": "frozen_checkpoint_calls_materialized", "job": job,
        "tasks": len(selected), "tasks_sha256": target_hash.hexdigest(),
        "protocol_sha256": protocol_sha256,
        "dispatch_manifest_sha256": file_digest(manifest_path),
        "selection_sha256": spec["selection_sha256"],
        "canonical_tasks_sha256": dispatch["canonical_tasks_sha256"],
        "analysis_task_map_sha256": dispatch["analysis_task_map_sha256"],
        "generator_sha256": file_digest(Path(__file__)),
        "interpretation": "Exact canonical row bytes in the frozen checkpoint selection order. "
                          "Restore the assignment-specific analysis mapping after inference.",
    }
    atomic_json(output / "manifest.json", result)
    return result
