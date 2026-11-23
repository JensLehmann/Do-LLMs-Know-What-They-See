"""Export likelihoods and activations with the validated pilot token conventions.

Main-study inputs require an exact binding in the frozen analysis protocol.
Feature buffers are disk-backed, so memory does not grow with cohort size.
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from analysis.checkpoint_diagnostics import encode_task, score_batch
from analysis.likelihood_tasks import diagnostic_tasks
from exposurelab.__main__ import load_design
from exposurelab.design import assigned_cell
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, write_jsonl
from exposurelab.provenance import environment_record, source_snapshot
from exposurelab.runtime import check_confirmation_gate, load_model


def extraction_binding(design_folder, tasks_path):
    """All source and input identities that a main protocol must explicitly bind."""
    here = Path(__file__).parent
    return {
        "version": "measurement-export-v2",
        "design_sha256": file_digest(design_folder / "manifest.json"),
        "tasks_sha256": file_digest(tasks_path),
        "tasks_manifest_sha256": file_digest(tasks_path.parent / "manifest.json"),
        "source_snapshot_sha256": source_snapshot()["sha256"],
        "analysis_sources_sha256": {
            name: file_digest(here / name)
            for name in ("measurement_export.py", "checkpoint_diagnostics.py", "likelihood_tasks.py")
        },
        "layer_fractions": [.25, .5, .75, 1.0],
        "positions": [-1, -2],
        "bare_tokenization": "No BOS/EOS; condition on the first content token.",
        "answer_tokenization": "Pilot chat prefix; score candidate tokens without end-of-turn.",
        "feature_dtype": "float16",
        "computation_dtype": "float32",
        "cuda_tf32": False,
        "weight_conversion": "Use the runtime-loaded weights, cast to float32 for computation.",
    }


def prepare_computation(model):
    """Keep scorer arithmetic stable across batching without changing its inputs."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return model.float()


def validate_inputs(design_folder, tasks_path, run, protocol_path):
    design, units = load_design(design_folder)
    if isinstance(run, bool) or not isinstance(run, int) or run not in range(design.runs):
        raise ValueError("Assignment run is outside the design.")
    manifest = read_json(tasks_path.parent / "manifest.json")
    binding = extraction_binding(design_folder, tasks_path)
    if (manifest["tasks_sha256"] != binding["tasks_sha256"]
            or manifest["design_sha256"] != binding["design_sha256"]):
        raise ValueError("Measurement input provenance differs.")
    tasks = list(read_jsonl(tasks_path))
    if len(tasks) != manifest["tasks"]:
        raise ValueError("Measurement task count differs.")
    # Regeneration checks wording, candidate identity, split and full coverage.
    # Matching only a checksum would not establish that the tasks fit this design.
    for observed, expected in zip(tasks, diagnostic_tasks(units), strict=True):
        if observed != expected:
            raise ValueError("Measurement tasks do not reproduce from the design.")
    if any(not unit.unit_id.startswith(design.name + ":") for unit in units):
        raise ValueError("Unit identities differ from the design namespace.")
    if design.name == "pilot":
        if design.units != 192:
            raise ValueError("Only the separate 192-unit development pilot is unrestricted.")
    elif design.name == "confirmatory":
        check_confirmation_gate(tasks, protocol_path)
        if protocol_path is None or read_json(protocol_path).get("likelihood_extraction") != binding:
            raise ValueError("Frozen protocol must bind these exact measurement inputs and code.")
    else:
        raise ValueError("Unknown study namespace.")
    return design, units, tasks, manifest, binding


def export_measurements(model, tokenizer, design, units, tasks, output, metadata, *,
                        device, batch_size, layers):
    """Export every task once; preserve incomplete outputs without a completion marker."""
    import numpy as np

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")
    if not tasks or not layers:
        raise ValueError("Measurement tasks and extraction layers are required.")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer must define padding or EOS.")
    by_id = {unit.unit_id: unit for unit in units}
    counts = {"assertions": 2 * len(units), "cue-only": len(units)}
    rows = {key: [] for key in counts}
    buffers = {}
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "metadata.json", metadata)
    state = {"status": "extracting", "pid": os.getpid(), "completed_tasks": 0,
             "total_tasks": len(tasks), "started_at": datetime.now(timezone.utc).isoformat()}

    def save():
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(output / "state.json", state)

    save()
    try:
        with (output / "scores.jsonl").open("x") as target:
            for start in range(0, len(tasks), batch_size):
                batch = tasks[start:start + batch_size]
                encoded = [encode_task(task, tokenizer) for task in batch]
                capture = [task["is_target"] and task["family"] in (
                    "heldout_assertion", "entity_cue") for task in batch]
                scores, vectors = score_batch(
                    model, encoded, device, pad, layers if any(capture) else ())
                for index, (task, score) in enumerate(zip(batch, scores, strict=True)):
                    for field in ("log_probability", "mean_log_probability"):
                        if score[field] is not None and not math.isfinite(score[field]):
                            raise ValueError("Nonfinite likelihood; preserve the incomplete attempt.")
                    target.write(json.dumps({
                        **{key: value for key, value in task.items() if key not in ("text", "continuation")},
                        **score, "text_sha256": digest([task["text"], task["continuation"]]),
                    }, allow_nan=False) + "\n")
                    if not capture[index]:
                        continue
                    key = "cue-only" if task["family"] == "entity_cue" else "assertions"
                    vector = vectors[index].astype(np.float16)
                    if (vector.ndim != 3 or vector.shape[:2] != (len(layers), 2)
                            or not np.isfinite(vector).all() or len(rows[key]) >= counts[key]):
                        raise ValueError("Invalid or excess activation records.")
                    if key not in buffers:
                        folder = output / key
                        folder.mkdir()
                        buffers[key] = np.lib.format.open_memmap(
                            folder / "features.partial.npy", mode="w+", dtype=np.float16,
                            shape=(counts[key], *vector.shape))
                    buffers[key][len(rows[key])] = vector
                    unit = by_id[task["unit_id"]]
                    entity_dose, fact_dose = assigned_cell(design, unit, metadata["run"])
                    rows[key].append({
                        "unit_id": unit.unit_id, "split": unit.split, "relation": unit.relation,
                        "entity_dose": entity_dose, "fact_dose": fact_dose,
                        "template": task["template"], "last_token_ids": encoded[index][0][-2:][::-1],
                        "text_sha256": digest(task["text"]),
                    })
                target.flush()
                os.fsync(target.fileno())
                state["completed_tasks"] += len(batch)
                save()
        exports = {}
        for key, count in counts.items():
            if len(rows[key]) != count:
                raise ValueError("Incomplete activation coverage.")
            folder = output / key
            buffers[key].flush()
            np.savez_compressed(folder / "features.npz", features=buffers[key])
            write_jsonl(folder / "rows.jsonl", rows[key])
            record = {**metadata, "cue_only": key == "cue-only",
                      "features_sha256": file_digest(folder / "features.npz"),
                      "rows_sha256": file_digest(folder / "rows.jsonl")}
            atomic_json(folder / "metadata.json", record)
            exports[key] = file_digest(folder / "metadata.json")
            del buffers[key]
            (folder / "features.partial.npy").unlink()
        atomic_json(output / "complete.json", {
            "status": "complete", "tasks": len(tasks),
            "scores_sha256": file_digest(output / "scores.jsonl"),
            "metadata_sha256": digest(metadata), "activation_exports_sha256": exports,
        })
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="stopped_before_completion", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        for buffer in buffers.values():
            buffer.flush()
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    for name in ("design", "tasks", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    design, units, tasks, manifest, binding = validate_inputs(
        args.design, args.tasks, args.run, args.protocol)
    if args.output.exists() or args.batch_size <= 0:
        raise ValueError("Use a fresh output and positive batch size.")
    model, tokenizer, identity = load_model(args.model, args.revision, args.device)
    model = prepare_computation(model)
    layers = sorted({max(1, round(model.config.num_hidden_layers * fraction))
                     for fraction in binding["layer_fractions"]})
    metadata = {
        "schema": 1, "model": identity, "run": args.run, "design": design.name,
        "tasks_sha256": binding["tasks_sha256"],
        "source_snapshot_sha256": binding["source_snapshot_sha256"],
        "analysis_source_sha256": file_digest(Path(__file__)),
        "binding": binding, "protocol_sha256": file_digest(args.protocol) if args.protocol else None,
        "environment": environment_record(), "layers": layers, "positions": [-1, -2],
        "batch_size": args.batch_size, "definitions": manifest["definitions"],
    }
    export_measurements(model, tokenizer, design, units, tasks, args.output, metadata,
                        device=args.device, batch_size=args.batch_size, layers=layers)
    print(f"Completed {len(tasks)} likelihood/cue inputs and both activation exports.")


if __name__ == "__main__":
    main()
