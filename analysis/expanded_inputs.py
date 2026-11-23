"""Verify complete expanded-study artifacts before producing analysis observations."""
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from analysis.expanded_scoring import REGISTRY, candidate_aliases, unit_observation, verify_prediction
from exposurelab.checkpoints import verify_model_files
from exposurelab.design import Design, Unit, expected_counts
from exposurelab.io import digest, file_digest, read_json, read_jsonl
from exposurelab.ledger import ExposureLedger


POLICY_SHA = "c3cc88be6d3f6834da149e25896e77e6a5f1fc960a13eeddef0e29db838d54bf"
PROTOCOL_SHA = "56f777fcbe5124b4b9fb3626b989d42ccac32cb648a05ed720331d2227085683"
CANONICAL_SHA = "693fb4946abc69cd60266b7acdd39f42b8a997195789f9d2340e418e8c0efca3"
TASKS_SHA = "11bee2cd8b7161939fffe53d33646b3848237d163f5412c8d66127a93b36bfd2"


def load_frame(study):
    policy_path, protocol_path = study / "training-policy-v4.json", study / "evaluation-protocol-v4.json"
    if file_digest(policy_path) != POLICY_SHA or file_digest(protocol_path) != PROTOCOL_SHA:
        raise ValueError("The final frozen policies differ.")
    policy, protocol = read_json(policy_path), read_json(protocol_path)
    canonical, task_path = study / "evaluation-inputs-v2/tasks.jsonl", study / "evaluation-inputs-balanced-v1/tasks.jsonl"
    if file_digest(canonical) != CANONICAL_SHA or file_digest(task_path) != TASKS_SHA:
        raise ValueError("Task data differ from their final frozen identity.")
    original_lines = Counter(canonical.read_bytes().splitlines(keepends=True))
    if original_lines != Counter(task_path.read_bytes().splitlines(keepends=True)):
        raise ValueError("Inference reordering changed a task's bytes.")
    tasks_list = list(read_jsonl(task_path))
    tasks = {r["task_id"]: r for r in tasks_list}
    if len(tasks_list) != 28560 or len(tasks) != len(tasks_list):
        raise ValueError("Expanded task coverage or uniqueness differs.")
    manifest = read_json(study / "design/manifest.json")
    design = Design.from_dict(manifest["design"])
    units = [Unit.from_dict(r) for r in read_jsonl(study / "design/units.jsonl")]
    if (design.units != 3456 or len(units) != 3456 or design.runs != 6
            or digest([asdict(u) for u in units]) != manifest["units_sha256"]
            or set(u.relation for u in units) != set(REGISTRY)):
        raise ValueError("Design is not the complete frozen expanded frame.")
    cells = Counter((u.relation, u.split, u.base_cell) for u in units)
    for relation in REGISTRY:
        for split, n in (("train", 9), ("validation", 9), ("test", 18)):
            if any(cells[(relation, split, cell)] != n for cell in range(6)):
                raise ValueError("Relation/split/base-cell balance differs.")
    stems = [tuple(name.split()[:2]) for u in units for name in u.entities]
    if len(stems) != len(set(stems)):
        raise ValueError("Unique-stem sensitivity is invalid for this frame.")
    for unit in units:
        candidate_aliases(unit)
    test_units = [u for u in units if u.split == "test"]
    grouped = defaultdict(dict)
    for task in tasks_list:
        grouped[task["unit_id"]][task["task_id"]] = task
    if any(len(grouped[u.unit_id]) != 16 for u in test_units):
        raise ValueError("A test unit lacks its complete task panel.")
    source = study / "runtime-source-v4"
    source_manifest = read_json(source / "source-variant.json")
    if file_digest(source / "source-variant.json") != policy["source_manifest_sha256"]:
        raise ValueError("Source manifest differs from the final policy.")
    for name, expected in source_manifest["files"].items():
        if file_digest(source / name) != expected:
            raise ValueError("Frozen source file changed: " + name)
    return design, units, test_units, tasks, grouped, policy, protocol, source


def verify_checkpoint(output, prepared, expected, policy, run, source):
    """Recompute weights, configuration, and actual optimizer-consumed counts."""
    latest = read_json(output / "latest.json")
    if latest["status"] != "complete":
        raise ValueError("A partial run cannot enter main analysis.")
    checkpoint = Path(latest["checkpoint"])
    if checkpoint.parent.resolve() != output.resolve():
        raise ValueError("Checkpoint belongs to a different output directory.")
    manifest = read_json(prepared / "manifest.json")
    if manifest["run"] != run or manifest["expected_counts"] != expected:
        raise ValueError("Prepared assignments differ from independent design counts.")
    metadata = read_json(checkpoint / "metadata.json")
    config = metadata["training_config"]
    provenance = read_json(output / "final-model/experiment-provenance.json")
    snapshot = read_json(output / "source-snapshot.json")
    if (snapshot["sha256"] != digest(snapshot["files"])
            or any(file_digest(source / name) != value for name, value in snapshot["files"].items())
            or config["source_snapshot_sha256"] != snapshot["sha256"]):
        raise ValueError("Training source identity differs.")
    required = {
        "model": policy["model"], "revision": policy["revision"],
        "learning_rate": policy["learning_rate"], "seed": policy["seeds"][str(run)],
        "global_batch_packs": 32, "total_packs": policy["total_packs"],
        "world_size": 8, "microbatch_packs": 4, "optimizer_foreach": "false",
        "warmup_fraction": .03, "reference_kl_coefficient": 5,
        "reference_parameter_layout": "full_shard", "reference_trainable_parameters": 0,
        "master_parameter_dtype": "float32", "forward_dtype": "bfloat16",
    }
    if (metadata["status"] != "complete" or provenance["status"] != "complete"
            or provenance["training_config"] != config
            or any(config.get(k) != v for k, v in required.items())
            or config["prepared_manifest_sha256"] != digest(manifest)):
        raise ValueError("Completed model differs from the frozen training configuration.")
    mask_folder = prepared.parent.parent / "streaming-reference-masks-v1" / f"run-{run:02d}"
    mask = read_json(mask_folder / "manifest.json")
    if (file_digest(mask_folder / "manifest.json") != config["reference_mask_manifest_sha256"]
            or mask["status"] != "reference_masks_verified_not_trained"
            or mask["packed_input_sha256"] != manifest["packs_sha256"]
            or mask["prepared_manifest_sha256"] != file_digest(prepared / "manifest.json")
            or mask["spans_sha256"] != file_digest(mask_folder / "spans.jsonl")
            or not mask["input_packs_unchanged"]):
        raise ValueError("Verified reference masks differ from training.")
    ledger_state = read_json(checkpoint / "ledger.json")
    ledger = ExposureLedger.from_state(ledger_state, manifest["packs_sha256"])
    ledger.assert_complete(expected)
    if (ledger.next_pack != policy["total_packs"] or ledger.next_update != policy["total_packs"] // 32
            or digest(ledger_state) != provenance["ledger_sha256"]
            or provenance["committed_passages"] != expected["passages"]):
        raise ValueError("Optimizer consumption or model/ledger binding differs.")
    reference = read_json(output / "reference-sharding-validation.json")
    if reference["status"] != "passed" or reference["maximum_logit_difference"] != 0:
        raise ValueError("Reference output equality was not established.")
    verify_model_files(output / "final-model", provenance["model_files_sha256"])
    return {
        "status": "weights_config_and_optimizer_ledger_verified", "run": run,
        "model_provenance_sha256": digest(provenance),
        "model_provenance_file_sha256": file_digest(output / "final-model/experiment-provenance.json"),
        "ledger_sha256": digest(ledger_state), "checkpoint_metadata_sha256": file_digest(checkpoint / "metadata.json"),
        "source_snapshot_sha256": snapshot["sha256"],
        "prepared_manifest_sha256": file_digest(prepared / "manifest.json"),
        "weight_files": provenance["model_files_sha256"],
    }


def load_predictions(folder, tasks, expected_source, policy, checkpoint_proof=None):
    rows, identities, observed_shards, declared_shards = {}, set(), set(), set()
    bindings = []
    expected_ids = list(tasks)
    for path in sorted(folder.glob("shard-*/predictions.jsonl")):
        metadata, complete = read_json(path.parent / "metadata.json"), read_json(path.parent / "complete.json")
        shard, shards = metadata["shard"], metadata["shards"]
        if (complete["status"] != "complete" or metadata["tasks_sha256"] != TASKS_SHA
                or metadata["protocol_sha256"] != PROTOCOL_SHA
                or metadata["source_snapshot_sha256"] != expected_source
                or metadata["prompt_mode"] != "chat" or metadata["option_surface_policy"] != "bare_or_space"
                or complete["metadata_sha256"] != digest(metadata)
                or complete["predictions_sha256"] != file_digest(path)):
            raise ValueError("Inference provenance or completed bytes differ.")
        if (metadata["torch"] != "2.13.0+cu130"
                or metadata["environment"]["packages"]["transformers"] != "4.57.1"):
            raise ValueError("Inference runtime differs from the validated environment.")
        if shard in observed_shards or shards not in (4, 8) or not 0 <= shard < shards:
            raise ValueError("Duplicate or unsupported inference shard.")
        observed_shards.add(shard)
        declared_shards.add(shards)
        identity = metadata["model"]
        if checkpoint_proof:
            if identity.get("experiment_provenance_sha256") != checkpoint_proof["model_provenance_sha256"]:
                raise ValueError("Predictions are from a different trained model.")
        elif identity != {"model": policy["model"], "revision": policy["revision"]}:
            raise ValueError("Baseline model differs.")
        identities.add(digest(identity))
        shard_rows = list(read_jsonl(path))
        if ([r["task_id"] for r in shard_rows] != expected_ids[shard::shards]
                or len(shard_rows) != complete["tasks"]):
            raise ValueError("Shard does not contain its exact expected tasks.")
        for row in shard_rows:
            tid = row["task_id"]
            if tid in rows:
                raise ValueError("Repeated task across shards.")
            verify_prediction(tasks[tid], row)
            rows[tid] = row
        bindings.append({"path": str(path), "predictions_sha256": complete["predictions_sha256"],
                         "metadata_sha256": complete["metadata_sha256"],
                         "complete_sha256": file_digest(path.parent / "complete.json")})
    if (len(declared_shards) != 1 or observed_shards != set(range(next(iter(declared_shards))))
            or len(identities) != 1 or set(rows) != set(tasks)):
        raise ValueError("Model evaluation is incomplete or has mixed identities.")
    return rows, bindings


def verified_observations(study):
    """All six final models and one baseline, or no main analysis."""
    design, units, test_units, tasks, grouped, policy, protocol, source = load_frame(study)
    proofs, models, bindings, panels = {}, {}, {}, {}
    expected_source = None
    for run in range(6):
        name = f"run-{run:02d}"
        proof = verify_checkpoint(
            study / "training" / name, study / "streaming-aligned-v1" / name,
            expected_counts(design, units, run), policy, run, source)
        if expected_source is not None and expected_source != proof["source_snapshot_sha256"]:
            raise ValueError("Completed models use different sources.")
        expected_source = proof["source_snapshot_sha256"]
        proofs[name] = proof
    if len({p["model_provenance_sha256"] for p in proofs.values()}) != 6:
        raise ValueError("Six distinct trained model identities are required.")
    for name in [*(f"run-{r:02d}" for r in range(6)), "original32B"]:
        rows, binding = load_predictions(study / "evaluation-v4" / name, tasks,
                                         expected_source, policy, proofs.get(name))
        models[name], bindings[name] = rows, binding
        panels[name] = [unit_observation(u, grouped[u.unit_id], rows) for u in test_units]
    return {
        "design": design, "test_units": test_units, "tasks": tasks, "models": models,
        "panels": panels, "checkpoint_proofs": proofs, "inference_bindings": bindings,
        "policy": policy, "protocol": protocol,
    }
