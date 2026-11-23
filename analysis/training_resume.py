"""Validate the exact frozen configuration and bytes of a time-limited main checkpoint."""
from pathlib import Path

from exposurelab.io import digest, file_digest, read_json
from exposurelab.ledger import ExposureLedger


def expected_training_config(protocol, job, manifest):
    settings = protocol["training"]
    return {
        "schema": 1, "prepared_manifest_sha256": digest(manifest),
        "source_snapshot_sha256": protocol["scientific_source"]["sha256"],
        "model": protocol["model"], "revision": protocol["revision"],
        "seed": job["seed"], "reference_trainable_parameters": 0,
        "reference_model": protocol["model"], "reference_revision": protocol["revision"],
        "reference_kl_direction": "KL(original_reference || student)",
        "background_only": False, "document_attention": "block_diagonal_causal",
        "reference_mask_manifest_sha256": job["mask_manifest_sha256"],
        **{key: settings[key] for key in (
            "learning_rate", "global_batch_packs", "total_packs", "warmup_fraction",
            "reference_kl_coefficient", "reference_kl_temperature", "reference_kl_chunk_size",
            "world_size", "master_parameter_dtype", "forward_dtype", "reference_dtype", "block_size")},
    }


def validate_partial_checkpoint(training_root, name, prepared, protocol, *, prior_evidence=None):
    """Hash all eight rank files before a matching resume; never deserialize them here."""
    settings = protocol["training"]
    jobs = {row["name"]: row for row in settings["treatments"] + [settings["matched_control"]]}
    if name not in jobs or Path(name).name != name:
        raise ValueError("Unknown main run.")
    job = jobs[name]
    prepared = Path(prepared)
    if file_digest(prepared / "manifest.json") != job["prepared_manifest_sha256"]:
        raise ValueError("Prepared manifest changed before checkpoint validation.")
    manifest = read_json(prepared / "manifest.json")
    if manifest["packs_sha256"] != job["packs_sha256"]:
        raise ValueError("Checkpoint data identity differs from the frozen run.")
    folder = Path(training_root) / "training" / name
    latest = read_json(folder / "latest.json")
    if latest["status"] != "incomplete_time_limit":
        raise ValueError("Only a normally time-limited checkpoint can resume automatically.")
    checkpoint = Path(latest["checkpoint"])
    if checkpoint.is_symlink() or checkpoint.resolve().parent != folder.resolve():
        raise ValueError("Checkpoint is outside its own run directory.")
    metadata = read_json(checkpoint / "metadata.json")
    expected = expected_training_config(protocol, job, manifest)
    if metadata["status"] != "incomplete_time_limit" or metadata["training_config"] != expected:
        raise ValueError("Checkpoint configuration differs from the frozen run.")
    ledger_path = checkpoint / "ledger.json"
    raw = read_json(ledger_path)
    ledger = ExposureLedger.from_state(raw, job["packs_sha256"])
    if (not 0 < ledger.next_update < settings["updates"]
            or ledger.next_pack != ledger.next_update * settings["global_batch_packs"]):
        raise ValueError("Checkpoint update and pack cursors are inconsistent.")
    for label, counts in (("entities", ledger.entities), ("pairs", ledger.pairs), ("facts", ledger.facts)):
        expected_counts = manifest["expected_counts"][label]
        if any(count < 0 or count > expected_counts.get(key, 0) for key, count in counts.items()):
            raise ValueError("Partial checkpoint contains impossible exposure counts.")
    if len(ledger.passage_ids) > manifest["expected_counts"]["passages"]:
        raise ValueError("Partial checkpoint contains too many committed presentations.")
    required = {"metadata.json", "ledger.json"} | {
        f"rank-{rank:02d}.pt" for rank in range(settings["world_size"])}
    entries = list(checkpoint.iterdir())
    if ({path.name for path in entries} != required
            or any(path.is_symlink() or not path.is_file() or path.stat().st_size == 0 for path in entries)):
        raise ValueError("The complete rank/metadata file set is required for resumption.")
    before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in entries}
    hashes = {path.name: file_digest(path) for path in sorted(entries)}
    after = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in entries}
    if before != after or read_json(folder / "latest.json") != latest:
        raise ValueError("Checkpoint changed during validation.")
    evidence = {
        "status": "matching_partial_checkpoint_bytes_verified",
        "checkpoint": str(checkpoint), "run": name,
        "next_update": ledger.next_update, "next_pack": ledger.next_pack,
        "training_config_sha256": digest(expected), "files_sha256": hashes,
        "ledger_sha256": digest(raw),
    }
    if prior_evidence is not None and evidence != prior_evidence:
        raise ValueError("Checkpoint bytes differ from the recorded handoff.")
    return evidence
