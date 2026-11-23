"""Validate full main-study checkpoints and make verified, self-contained copies."""

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path

from exposurelab.checkpoints import verify_model_files
from exposurelab.io import atomic_json, digest, file_digest, read_json
from exposurelab.ledger import ExposureLedger


def _inspect_completed_main_checkpoint(training_root, name, prepared, protocol_path, protocol_sha256):
    """Check complete delivery/configuration without publishing an admission record."""
    training_root, prepared, protocol_path = map(Path, (training_root, prepared, protocol_path))
    if file_digest(protocol_path) != protocol_sha256:
        raise ValueError("The main protocol hash differs.")
    protocol = read_json(protocol_path)
    settings = protocol["training"]
    jobs = {job["name"]: job for job in settings["treatments"] + [settings["matched_control"]]}
    if (protocol["status"] != "frozen" or protocol["units"] != 3072
            or settings["updates"] != 4425 or settings["total_packs"] != 141600
            or set(jobs) != {*(f"run-{i:02d}" for i in range(6)), "matched-control"}
            or name not in jobs or Path(name).name != name):
        raise ValueError("Unknown job or incorrect frozen main-study scope.")
    job = jobs[name]
    folder = training_root / "training" / name
    latest = read_json(folder / "latest.json")
    if latest["status"] != "complete":
        raise ValueError("A partial-dose checkpoint cannot enter main measurements.")
    checkpoint = Path(latest["checkpoint"])
    model = folder / "final-model"
    if (checkpoint.is_symlink() or checkpoint.resolve().parent != folder.resolve()
            or model.is_symlink() or not model.is_dir()):
        raise ValueError("Checkpoint/model storage is outside its expected job directory.")
    if file_digest(prepared / "manifest.json") != job["prepared_manifest_sha256"]:
        raise ValueError("Prepared stream metadata differs from the frozen job.")
    manifest = read_json(prepared / "manifest.json")
    if manifest["packs_sha256"] != job["packs_sha256"] or manifest["packs"] != settings["total_packs"]:
        raise ValueError("The prepared pack stream differs.")
    provenance_path = model / "experiment-provenance.json"
    provenance = read_json(provenance_path)
    config = provenance["training_config"]
    expected = {
        "model": protocol["model"], "revision": protocol["revision"],
        "source_snapshot_sha256": protocol["scientific_source"]["sha256"],
        "prepared_manifest_sha256": digest(manifest),
        "reference_mask_manifest_sha256": job["mask_manifest_sha256"],
        "seed": job["seed"], "reference_trainable_parameters": 0,
        "reference_model": protocol["model"], "reference_revision": protocol["revision"],
        "reference_kl_direction": "KL(original_reference || student)",
        "background_only": False, "document_attention": "block_diagonal_causal",
        "block_size": settings["block_size"],
        **{key: settings[key] for key in (
            "learning_rate", "global_batch_packs", "total_packs", "warmup_fraction",
            "reference_kl_coefficient", "reference_kl_temperature", "reference_kl_chunk_size",
            "world_size", "master_parameter_dtype", "forward_dtype", "reference_dtype")},
    }
    if provenance["status"] != "complete" or any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Completed model configuration does not match the frozen job.")
    checkpoint_meta = read_json(checkpoint / "metadata.json")
    if checkpoint_meta["status"] != "complete" or checkpoint_meta["training_config"] != config:
        raise ValueError("Final model and final checkpoint configurations differ.")
    raw_ledger = read_json(checkpoint / "ledger.json")
    ledger = ExposureLedger.from_state(raw_ledger, job["packs_sha256"])
    ledger.assert_complete(manifest["expected_counts"])
    if (ledger.next_update != 4425 or ledger.next_pack != 141600
            or digest(raw_ledger) != provenance["ledger_sha256"]
            or len(ledger.passage_ids) != provenance["committed_passages"]):
        raise ValueError("The completed exposure ledger is inconsistent.")
    identity = {"path": str(model.resolve()), "experiment_provenance_sha256": digest(provenance)}
    expected_files = provenance["model_files_sha256"]
    if (not expected_files or "config.json" not in expected_files
            or not any(name.endswith(".safetensors") for name in expected_files)
            or any(Path(filename).name != filename for filename in expected_files)):
        raise ValueError("The final-model file manifest is incomplete or unsafe.")
    entries = list(model.iterdir())
    if (any(path.is_symlink() or not path.is_file() for path in entries)
            or {path.name for path in entries} != set(expected_files) | {"experiment-provenance.json"}):
        raise ValueError("Final-model files differ from the self-contained export manifest.")
    return {
        "status": "delivery_and_configuration_verified_weight_copy_pending",
        "job": name, "protocol_sha256": protocol_sha256,
        "origin_identity": identity, "model_directory": str(model),
        "provenance_file_sha256": file_digest(provenance_path),
        "model_files_sha256": expected_files,
        "ledger_sha256": provenance["ledger_sha256"],
    }


def completed_main_checkpoint(training_root, name, prepared, protocol_path, protocol_sha256):
    """Check delivery/configuration and controller admission before measurement."""
    gate = _inspect_completed_main_checkpoint(
        training_root, name, prepared, protocol_path, protocol_sha256)
    path = Path(training_root) / "training" / name / "main-verification.json"
    verification = read_json(path)
    if (verification["status"] != "complete_and_verified"
            or verification["protocol_sha256"] != protocol_sha256
            or verification["model_identity"] != gate["origin_identity"]
            or verification["ledger_sha256"] != gate["ledger_sha256"]):
        raise ValueError("The training controller's independent completion verification differs.")
    return {**gate, "main_verification_sha256": file_digest(path)}


def certify_main_checkpoint(training_root, name, prepared, protocol_path, protocol_sha256):
    """Publish controller admission only after full configuration, ledger and weight checks."""
    gate = _inspect_completed_main_checkpoint(
        training_root, name, prepared, protocol_path, protocol_sha256)
    model = Path(gate["model_directory"])
    verify_model_files(model, gate["model_files_sha256"])
    path = Path(training_root) / "training" / name / "main-verification.json"
    if path.exists():
        return completed_main_checkpoint(
            training_root, name, prepared, protocol_path, protocol_sha256)
    provenance = read_json(model / "experiment-provenance.json")
    record = {
        "status": "complete_and_verified", "protocol_sha256": protocol_sha256,
        "model_identity": gate["origin_identity"], "ledger_sha256": gate["ledger_sha256"],
        "committed_passages": provenance["committed_passages"],
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    import json
    import tempfile
    descriptor, temporary = tempfile.mkstemp(prefix=".main-verification-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Publish atomically without overwriting another controller's record.
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
    return completed_main_checkpoint(
        training_root, name, prepared, protocol_path, protocol_sha256)


def copy_verified_model(gate, destination):
    """Verify source bytes while copying, then independently hash the destination."""
    if gate["status"] != "delivery_and_configuration_verified_weight_copy_pending":
        raise ValueError("A verified main delivery/configuration gate is required.")
    source, destination = Path(gate["model_directory"]), Path(destination)
    temporary = destination.with_name(destination.name + ".partial")
    receipt_path = destination.with_name(destination.name + ".copy-verification.json")
    if destination.exists() or temporary.exists() or receipt_path.exists():
        raise ValueError("Preserve an existing model copy or partial copy.")
    provenance_path = source / "experiment-provenance.json"
    if file_digest(provenance_path) != gate["provenance_file_sha256"]:
        raise ValueError("Model provenance changed before copying.")
    before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns)
              for path in source.iterdir()}
    expected = gate["model_files_sha256"]
    if set(before) != set(expected) | {"experiment-provenance.json"}:
        raise ValueError("Source file set changed before copying.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary.mkdir(mode=0o700)
    total = 0
    for filename, checksum in expected.items():
        path = source / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("Model copies must not follow source symlinks.")
        h = hashlib.sha256()
        with path.open("rb") as reader, (temporary / filename).open("xb") as writer:
            for block in iter(lambda: reader.read(16 * 1024 * 1024), b""):
                writer.write(block)
                h.update(block)
                total += len(block)
            writer.flush()
            os.fsync(writer.fileno())
        if h.hexdigest() != checksum:
            raise ValueError("A source model file differs from its training checksum.")
    (temporary / "experiment-provenance.json").write_bytes(provenance_path.read_bytes())
    verify_model_files(temporary, expected)
    if file_digest(temporary / "experiment-provenance.json") != gate["provenance_file_sha256"]:
        raise ValueError("Copied provenance differs.")
    after = {path.name: (path.stat().st_size, path.stat().st_mtime_ns)
             for path in source.iterdir()}
    if before != after:
        raise ValueError("The source changed during model staging.")
    os.replace(temporary, destination)
    provenance = read_json(destination / "experiment-provenance.json")
    identity = {"path": str(destination.resolve()), "experiment_provenance_sha256": digest(provenance)}
    if identity["experiment_provenance_sha256"] != gate["origin_identity"]["experiment_provenance_sha256"]:
        raise ValueError("Staging changed the logical checkpoint identity.")
    receipt = {
        "status": "main_model_copy_verified", "job": gate["job"],
        "protocol_sha256": gate["protocol_sha256"],
        "origin_identity": gate["origin_identity"], "execution_identity": identity,
        "model_files_sha256": expected, "copied_model_bytes": total,
        "provenance_file_sha256": gate["provenance_file_sha256"],
        "ledger_sha256": gate["ledger_sha256"],
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(receipt_path, receipt)
    return receipt
