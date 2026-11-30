"""Package completed expanded-study evidence; large model weights stay remote."""
import argparse
import io
import json
from pathlib import Path
import tarfile

from exposurelab.io import digest, file_digest, read_json


STATUS = "complete_verified_expanded_behavioral_report"
MODEL_NAMES = {*(f"run-{r:02d}" for r in range(6)), "original32B"}


def evidence_files(root):
    """Return an explicit file allowlist, validating completion and provenance."""
    root = root.resolve()
    study = root / "expanded16-main-v2"
    analysis = root / "expanded-analysis-v1"
    report = read_json(analysis / "report.json")
    complete = read_json(analysis / "complete.json")
    if (report["status"] != STATUS or complete["status"] != STATUS
            or complete["report_sha256"] != file_digest(analysis / "report.json")
            or complete["observations_sha256"] != file_digest(analysis / "unit-observations.jsonl")
            or report["models"] != 6 or report["test_units"] != 1728
            or set(report["inference_bindings"]) != MODEL_NAMES
            or set(report["checkpoint_proofs"]) != MODEL_NAMES - {"original32B"}):
        raise ValueError("Require the complete verified main analysis.")
    paths = set()

    def add(path, expected_hash=None):
        path = Path(path)
        resolved = path.resolve()
        if (not resolved.is_relative_to(root) or path.is_symlink()
                or resolved != path.absolute() or not path.is_file()):
            raise ValueError("Evidence path is missing, indirect or outside the study: " + str(path))
        if expected_hash is not None and file_digest(path) != expected_hash:
            raise ValueError("Evidence differs from the completed analysis: " + str(path))
        paths.add(path)

    for name in ("report.json", "complete.json", "README.md", "unit-observations.jsonl"):
        add(analysis / name)
    for name in ("manifest.json", "units.jsonl"):
        add(study / "design" / name)
    for folder in ("evaluation-inputs-v2", "evaluation-inputs-balanced-v1"):
        add(study / folder / "tasks.jsonl")
        add(study / folder / "manifest.json")
    for filename, key in (("training-policy-v4.json", "training_policy_sha256"),
                          ("evaluation-protocol-v4.json", "protocol_sha256")):
        add(study / filename, report[key])
    add(study / "streaming-complete.json")
    add(study / "alignment-equivalence.json")

    for name, bindings in report["inference_bindings"].items():
        observed, widths = set(), set()
        for binding in bindings:
            predictions = Path(binding["path"])
            if predictions.parent.parent != study / "evaluation-v4" / name:
                raise ValueError("Inference binding belongs to a different model directory.")
            metadata = read_json(predictions.parent / "metadata.json")
            completion = read_json(predictions.parent / "complete.json")
            shard, width = metadata["shard"], metadata["shards"]
            if (digest(metadata) != binding["metadata_sha256"]
                    or completion["status"] != "complete"
                    or shard in observed or width not in (4, 8)
                    or not 0 <= shard < width):
                raise ValueError("Inference binding is incomplete or duplicated.")
            observed.add(shard)
            widths.add(width)
            add(predictions, binding["predictions_sha256"])
            add(predictions.parent / "metadata.json")
            add(predictions.parent / "complete.json", binding["complete_sha256"])
        if len(widths) != 1 or observed != set(range(next(iter(widths)))):
            raise ValueError("Inference shard coverage is incomplete.")

    for name, proof in report["checkpoint_proofs"].items():
        output = study / "training" / name
        latest = read_json(output / "latest.json")
        checkpoint = Path(latest["checkpoint"])
        if latest["status"] != "complete" or checkpoint.parent != output:
            raise ValueError("Latest checkpoint differs from the verified complete run.")
        add(checkpoint / "metadata.json", proof["checkpoint_metadata_sha256"])
        ledger = read_json(checkpoint / "ledger.json")
        if digest(ledger) != proof["ledger_sha256"]:
            raise ValueError("Optimizer ledger differs from the analyzed run.")
        add(checkpoint / "ledger.json")
        add(output / "latest.json")
        add(output / "source-snapshot.json")
        add(output / "reference-sharding-validation.json")
        add(output / "training.jsonl")
        add(output / "final-model/experiment-provenance.json",
            proof["model_provenance_file_sha256"])
        add(study / "streaming-aligned-v1" / name / "manifest.json",
            proof["prepared_manifest_sha256"])
        for filename in ("manifest.json", "spans.jsonl"):
            add(study / "streaming-reference-masks-v1" / name / filename)

    for source, manifest_name in (
        (root / "inputs/analysis-source-v1", "analysis-source-manifest.json"),
        (study / "runtime-source-v4", "source-variant.json"),
    ):
        record = read_json(source / manifest_name)
        add(source / manifest_name)
        for relative, checksum in record["files"].items():
            add(source / relative, checksum)
    return sorted(paths)


def archive(root, destination):
    root, destination = root.resolve(), destination.resolve()
    temporary = destination.with_name(destination.name + ".incomplete")
    receipt = destination.with_name(destination.name + ".json")
    if any(p.exists() for p in (destination, temporary, receipt)):
        raise FileExistsError("Archive attempts are immutable; inspect an existing attempt.")
    paths = evidence_files(root)
    if destination.is_relative_to(root) and destination in paths:
        raise ValueError("The archive cannot contain itself.")
    manifest = {
        "schema": 1, "status": "completed_expanded_study_evidence_archive",
        "files": {str(p.relative_to(root)): {"sha256": file_digest(p), "bytes": p.stat().st_size}
                  for p in paths},
        "excluded": [
            "Serialized model and optimizer weights remain on the remote filesystem.",
            "Packed token streams remain remote; their manifests and source recipes are included.",
            "This archive is a working collection and differs from the released data.",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("xb") as raw:
        with tarfile.open(fileobj=raw, mode="w:gz", compresslevel=1) as tar:
            for path in paths:
                name = str(path.relative_to(root))
                info = tar.gettarinfo(str(path), arcname=name)
                if not info.isfile() or info.size != manifest["files"][name]["bytes"]:
                    raise ValueError("An input changed during packaging.")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
            info = tarfile.TarInfo("bundle-manifest.json")
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    # Verify the serialized evidence, not only the files observed before writing.
    import hashlib
    with tarfile.open(temporary, mode="r:gz") as tar:
        members = tar.getmembers()
        if ({m.name for m in members} != set(manifest["files"]) | {"bundle-manifest.json"}
                or len(members) != len(manifest["files"]) + 1):
            raise ValueError("Archive member coverage differs.")
        for member in members:
            if not member.isfile():
                raise ValueError("Archive contains a non-file member.")
            if member.name == "bundle-manifest.json":
                continue
            handle = tar.extractfile(member)
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            if checksum != manifest["files"][member.name]["sha256"]:
                raise ValueError("Archived bytes differ from their evidence hash.")
    temporary.rename(destination)
    result = {"status": manifest["status"], "archive_sha256": file_digest(destination),
              "files": len(paths), "bytes": destination.stat().st_size,
              "manifest_sha256": digest(manifest)}
    with receipt.open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(archive(args.root, args.output)))


if __name__ == "__main__":
    main()
