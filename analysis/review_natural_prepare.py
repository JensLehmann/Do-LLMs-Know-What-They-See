"""Prepare a compact, portable cache from verified captured natural features."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from exposurelab.io import atomic_json, file_digest, read_json, read_jsonl, write_jsonl
from analysis.review_natural_baselines import MODELS


def portable_units(units):
    """Allowlist numeric analysis fields; no names, source passages or endpoints."""
    block_order = {name: index for index, name in enumerate(sorted({u["block_id"] for u in units}))}
    return [{
        "unit_id": f"candidate-{index:04d}",
        "block_id": f"block-{block_order[u['block_id']]:04d}",
        "split": u["split"], "relation": u["relation"],
        "detected_affirmative_evidence": u["detected_affirmative_evidence"],
        "corpus_counts": {name: u["corpus_counts"].get(name) for name in (
            "subject_phrase", "object_phrase", "pair_proximity_count")},
        "subject_name_length": len(u["subject_name"]),
        "object_name_length": len(u["target_name"]),
        "ambiguous_primary_subject_name_within_frame": u["ambiguous_primary_subject_name_within_frame"],
        "source_annotation_counts": {name: u["source_annotation_counts"].get(name, 0)
                                     for name in ("retrieved_records", "annotation_inputs")},
    } for index, u in enumerate(units)]


def prepare(root, output, freeze_dir):
    import numpy as np
    from analysis.natural_data import load_features
    from analysis.cross_natural_inference import load_cache
    root, output, freeze_dir = Path(root), Path(output), Path(freeze_dir)
    freeze = read_json(freeze_dir / "freeze.json")
    if freeze["protocol_sha256"] != file_digest(freeze_dir / "PROTOCOL.md"):
        raise ValueError("Frozen protocol changed.")
    original_dir = root / ".private/natural-main-inputs-v1"
    manifest = read_json(original_dir / "manifest.json")
    for name in ("units.jsonl", "feature-tasks.jsonl"):
        if file_digest(original_dir / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Original natural input hash differs: {name}")
    units = list(read_jsonl(original_dir / "units.jsonl"))
    tasks = list(read_jsonl(original_dir / "feature-tasks.jsonl"))
    original_frame = [(u["unit_id"], u["block_id"], u["split"]) for u in units]
    if len(units) != 1577:
        raise ValueError("Original candidate frame changed.")
    output.mkdir(parents=True, exist_ok=False)
    cache = {
        "schema": "review_natural_numeric_cache_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "freeze_sha256": file_digest(freeze_dir / "freeze.json"),
        "protocol_sha256": freeze["protocol_sha256"],
        "models": {}, "files_sha256": {},
        "original_units_sha256": file_digest(original_dir / "units.jsonl"),
        "original_protocol_sha256": file_digest(original_dir / "protocol.json"),
        "original_feature_tasks_sha256": file_digest(original_dir / "feature-tasks.jsonl"),
        "weights": "Candidate weight one; bootstrap integer block multiplicities within split.",
    }
    cross_folder = root / ".private/cross-natural-analysis-v1/cache"
    cross_units, cross_panels = load_cache(cross_folder, verify=True)
    cache["cross_cache_manifest_sha256"] = file_digest(cross_folder / "manifest.json")
    cross_manifest = read_json(cross_folder / "manifest.json")
    for model in MODELS:
        if model in ("base", "rlvr"):
            model_units = units
            feature = load_features(
                root / ".private/observations/natural-main-v1", model, units, tasks,
                tasks_sha256=cache["original_feature_tasks_sha256"], collected=True)
            feature_binding = feature["complete_sha256"]
        else:
            model_units = cross_units[model]
            feature = cross_panels[model]["feature"]
            feature_binding = cross_manifest["models"][model]["feature_complete_sha256"]
        if [(u["unit_id"], u["block_id"], u["split"]) for u in model_units] != original_frame:
            raise ValueError("Panel frame identity changed.")
        units_file = f"{model}-units.jsonl"
        write_jsonl(output / units_file, portable_units(model_units))
        spec = {"units": units_file, "layers": feature["layers"],
                "original_feature_complete_sha256": feature_binding}
        for name, family in (("cue", "cue"), ("assertion", "assertion")):
            filename = f"{model}-{name}.npy"
            values = feature["matrices"][family, 0][:, :, 0, :]
            compressed = values.astype(np.float16)
            if not np.array_equal(values, compressed.astype(values.dtype)):
                raise ValueError("Compact float16 export would lose captured information.")
            np.save(output / filename, compressed, allow_pickle=False)
            spec[name] = filename
            spec[name + "_shape"] = list(compressed.shape)
        cache["models"][model] = spec
        del feature
    cache["files_sha256"] = {p.name: file_digest(p) for p in sorted(output.iterdir()) if p.is_file()}
    atomic_json(output / "manifest.json", cache)
    return cache


def load_inputs(folder, *, verify=True):
    import numpy as np
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    if manifest["schema"] != "review_natural_numeric_cache_v1" or set(manifest["models"]) != set(MODELS):
        raise ValueError("Unexpected fixed comparison cache schema or panels.")
    if verify:
        for name, expected in manifest["files_sha256"].items():
            if file_digest(folder / name) != expected:
                raise ValueError(f"Portable cache changed: {name}")
    units, features, frame = {}, {}, None
    for model in MODELS:
        spec = manifest["models"][model]
        units[model] = list(read_jsonl(folder / spec["units"]))
        current = [(u["unit_id"], u["split"], u["block_id"]) for u in units[model]]
        if frame is not None and current != frame:
            raise ValueError("Portable panels do not preserve paired block frame.")
        frame = current
        features[model] = {
            "layers": spec["layers"],
            **{name: np.load(folder / spec[name], mmap_mode="r", allow_pickle=False)
               for name in ("cue", "assertion")},
        }
    return units, features, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.root, args.output, args.freeze_dir)
    print({"panels": list(manifest["models"]), "output": str(args.output),
           "manifest_sha256": file_digest(args.output / "manifest.json")})


if __name__ == "__main__":
    main()
