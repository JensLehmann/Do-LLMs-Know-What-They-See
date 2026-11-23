"""Technical-only acceptance of fixed-kernel Qwen inference and original overlap.

This module changes no response scoring or statistical estimator. All outcome
comparison is restricted to the already specified shared original controls.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys

WRAPPER_SHA = "a4dff308ff17e33eb983a1cbb97023767b7a2634655100b9f28977e004fa9c96"
KERNEL_POLICY_SHA = "17a762bdf7a9764dc6e9ffd8710453833bc7a672bbd47d42d072bdfd65a0223d"
HELPER_SHA = "024e85b66c88c0091a2167c62daec6e59afc1587feb905e6d61300c0964c3e5a"
QUALIFICATION_SHA = "92a40b693dfccffb9bd1d6540d1acd557f0fb4100271b3b64cc97537214249c3"
MAIN_MANIFEST_SHA = "bf0519aee94639ba2286ce6e51c77486566711a61b6899367247c6d1181fc425"
PILOT_MANIFEST_SHA = "90105302c46697bf49c5f255f85c025b68c208c5e83ed5b7bc94e7bd4b795b51"
MODEL_ID = "Qwen/Qwen3.8-27B"
REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
OVERLAP_STATUS = "passed_fixed_native_original_cross_node_overlap_v2"
BUNDLE_KIND = "qwen_fixed_original_overlap_bundle_v1"
RUNTIME_LOCATORS = ("measurement_wrapper", "kernel_helper", "kernel_policy", "qualification", "main_inputs", "pilot_inputs")
OVERLAP_COUNTS = {"frequency_control": 48, "new_option_code": 384,
                  "new_supplied_name_to_code": 384, "instruction_control": 96}
COMPARE_FIELDS = ("rendered_prompt", "input_token_ids", "generated_token_ids", "response",
                  "stripped_response", "scoring", "hit_token_cap", "ended_with_eos",
                  "option_log_probabilities", "option_prefix_spellings", "option_probabilities",
                  "option_mass", "expected_score")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_wrapper(path):
    require(sha(path) == WRAPPER_SHA, "Fixed measurement wrapper changed.")
    spec = importlib.util.spec_from_file_location("_qwen_fixed_measurement_validation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runtime(index):
    wrapper = load_wrapper(Path(index["measurement_wrapper"]))
    require(sha(index["kernel_helper"]) == HELPER_SHA and sha(index["kernel_policy"]) == KERNEL_POLICY_SHA,
            "Fixed numerical policy/helper changed.")
    policy = read(index["kernel_policy"])
    qualification = wrapper.validate_qualification(Path(index["qualification"]), QUALIFICATION_SHA, policy)
    overlays = {}
    for phase, expected in (("main", MAIN_MANIFEST_SHA), ("pilot", PILOT_MANIFEST_SHA)):
        inputs = Path(index[phase + "_inputs"])
        require(sha(inputs / "manifest.json") == expected, "Wrong fixed " + phase + " packet.")
        binding = wrapper.validate_overlay(inputs, QUALIFICATION_SHA, qualification)
        protocol = read(inputs / "protocol.json")
        require(protocol.get("study_phase", "main") == phase, "Measurement phase differs.")
        overlays[phase] = {"manifest_sha256": expected, "binding": binding}
    bound = {"schema": 1, "wrapper_sha256": WRAPPER_SHA, "helper_sha256": HELPER_SHA,
             "policy_sha256": KERNEL_POLICY_SHA, "qualification_sha256": QUALIFICATION_SHA,
             "device": policy["device"], "runtime": policy["runtime"], "overlays": overlays,
             "cross_node_overlap_required": True,
             "cross_node_overlap_status_required": OVERLAP_STATUS,
             "sidecar_required": "native-kernel-policy-complete.json"}
    return bound, policy, qualification


def validate_guard_receipt(receipt, policy):
    require(receipt["schema"] == 1 and receipt["unseen_keys_allowed"] is False
            and receipt["online_autotuning_allowed"] is False, "Unsafe or unknown guard receipt.")
    require(receipt["policy_content_sha256"] == digest(policy), "Guard used another kernel policy.")
    expected = {(k["identity"]["kernel_id"], canonical(e["key"]))
                for k in policy["kernels"] for e in k["entries"]}
    calls = receipt["calls"]
    observed = [(c["kernel_id"], canonical(c["key"])) for c in calls]
    require(len(observed) == len(set(observed)) == 8 and set(observed) == expected
            and len({k for k, _ in observed}) == 7
            and all(type(c["count"]) is int and c["count"] > 0 for c in calls),
            "Missing, repeated or unqualified native kernel calls.")


def validate_sidecar(directory, meta, *, packet_sha, binding, policy, expected_tasks):
    directory = Path(directory)
    require(not (directory / "native-kernel-policy-failed.json").exists(), "Failed fixed-policy shard.")
    complete_path = directory / "native-kernel-policy-complete.json"
    require(complete_path.is_file(), "Missing mandatory fixed-policy completion sidecar.")
    sidecar = read(complete_path)
    start_path = directory / "native-kernel-policy-start.json"
    start = read(start_path)
    require(sidecar["status"] == "complete_fixed_native_kernel_measurement"
            and start["status"] == "started_fixed_native_kernel_measurement"
            and sidecar["start_sidecar_sha256"] == sha(start_path), "Fixed-policy lifecycle binding differs.")
    fixed = {"schema": 1, "wrapper_sha256": WRAPPER_SHA, "helper_sha256": HELPER_SHA,
             "policy_sha256": KERNEL_POLICY_SHA, "qualification_sha256": QUALIFICATION_SHA,
             "native_sources": meta["source_files"], "input_manifest_sha256": packet_sha,
             "overlay_binding": binding, "model_label": meta["model_label"], "panel": "measured",
             "shard": meta["shard"], "shards": meta["shards"], "expected_tasks": expected_tasks,
             "cross_node_overlap_pending": binding["cross_node_overlap_pending"]}
    require(all(sidecar.get(k) == v and start.get(k) == v for k, v in fixed.items()),
            "Fixed-policy sidecar identity or coverage differs.")
    hardware = sidecar["hardware_runtime"]
    require(hardware == start["hardware_runtime"] and hardware["device"] == policy["device"]
            and hardware["runtime"] == policy["runtime"] and hardware["device_argument"] == "cuda:0"
            and hardware["threads"] == 1 and hardware["matmul_allow_tf32"] is False
            and hardware["allow_bf16_reduced_precision_reduction"] is True,
            "Fixed-policy hardware/runtime differs.")
    require(sidecar["guard_context_restored"] is True, "Fixed-policy guard was not restored.")
    validate_guard_receipt(sidecar["guard_receipt"], policy)
    for name, field in (("metadata.json", "metadata_sha256"), ("predictions.jsonl", "predictions_sha256"),
                        ("complete.json", "native_completion_sha256")):
        require(sha(directory / name) == sidecar[field], "Fixed-policy/native file binding differs.")
    native = read(directory / "complete.json")
    require(native["status"] == "complete" and native["panel"] == "measured"
            and native["tasks"] == expected_tasks
            and native["metadata_sha256"] == sidecar["metadata_sha256"]
            and native["predictions_sha256"] == sidecar["predictions_sha256"],
            "Native and fixed-policy completions differ.")
    return {"shard": meta["shard"], "model_label": meta["model_label"],
            "fixed_sidecar_sha256": sha(complete_path), "start_sha256": sha(start_path),
            "metadata_sha256": sidecar["metadata_sha256"],
            "predictions_sha256": sidecar["predictions_sha256"],
            "native_completion_sha256": sidecar["native_completion_sha256"]}


def panel_receipts(root, label, inputs, bound, policy, *, phase):
    root, inputs = Path(root), Path(inputs)
    protocol, manifest = read(inputs / "protocol.json"), read(inputs / "manifest.json")
    tasks = [json.loads(line) for line in (inputs / "tasks.jsonl").read_text().splitlines() if line]
    expected_manifest = bound["overlays"][phase]["manifest_sha256"]
    require(sha(inputs / "manifest.json") == expected_manifest, "Panel uses another fixed packet.")
    receipts, seen, counts, identities = [], set(), set(), set()
    for path in sorted(root.glob("shard-*/metadata.json")):
        meta = read(path)
        require(meta["study_phase"] == phase and meta["model_label"] == label
                and meta["manifest_sha256"] == expected_manifest
                and meta["tasks_sha256"] == manifest["files"]["tasks.jsonl"]
                and meta["source_files"] == protocol["source_files"] and meta["panel"] == "measured"
                and type(meta["shard"]) is int and type(meta["shards"]) is int
                and meta["shards"] > 0 and 0 <= meta["shard"] < meta["shards"]
                and meta["shard"] not in seen, "Wrong, repeated or incomplete fixed measurement shard.")
        if label == "original":
            require(meta["model_identity"].get("model") == MODEL_ID
                    and meta["model_identity"].get("revision") == REVISION, "Wrong original checkpoint.")
        identities.add(digest(meta["model_identity"]))
        ids = [task["task_id"] for task in tasks[meta["shard"]::meta["shards"]]]
        require(meta["task_ids_sha256"] == digest(ids), "Fixed shard task assignment differs.")
        receipts.append(validate_sidecar(path.parent, meta, packet_sha=expected_manifest,
            binding=bound["overlays"][phase]["binding"], policy=policy, expected_tasks=len(ids)))
        seen.add(meta["shard"]); counts.add(meta["shards"])
    require(len(counts) == len(identities) == 1 and seen == set(range(next(iter(counts)))),
            "All fixed measurement shards are required.")
    return receipts, tasks, next(iter(identities))


def relative_path(root, name):
    """Resolve only canonical relative POSIX locators, never a fallback path."""
    require(isinstance(name, str) and bool(name) and "\\" not in name and ":" not in name,
            "Bundle locator must be a relative POSIX path.")
    rel = Path(name)
    require(not rel.is_absolute() and rel.parts and ".." not in rel.parts
            and "." not in rel.parts and rel.as_posix() == name,
            "Absolute, traversal or noncanonical bundle locator rejected.")
    root = Path(root).resolve()
    path = root
    for part in rel.parts:
        path = path / part
        require(not path.is_symlink(), "Bundle symlink rejected.")
    require(path.resolve().is_relative_to(root), "Bundle locator escaped its root.")
    return path


def resolve_bundle_index(index, root):
    require(set(index) == {"fixed_runtime", "controller_source", "pilot_original", "main_original"},
            "Unexpected portable index fields.")
    require(set(index["fixed_runtime"]) == set(RUNTIME_LOCATORS), "Incomplete portable runtime index.")
    resolved = {name: str(relative_path(root, index[name]))
                for name in ("controller_source", "pilot_original", "main_original")}
    resolved["fixed_runtime"] = {name: str(relative_path(root, value))
                                 for name, value in index["fixed_runtime"].items()}
    return resolved


def validate_bundle(root, expected_manifest_sha=None):
    root = Path(root).resolve()
    path = relative_path(root, "bundle-manifest.json")
    if expected_manifest_sha is not None:
        require(sha(path) == expected_manifest_sha, "Portable bundle manifest changed.")
    manifest = read(path)
    require(manifest.get("schema") == 1 and manifest.get("kind") == BUNDLE_KIND,
            "Wrong portable overlap bundle.")
    files = manifest["files"]
    require(isinstance(files, dict) and "input-index.json" in files
            and "verifier/qwen_fixed_inference.py" in files, "Bundle index/verifier is missing.")
    for name, expected in files.items():
        target = relative_path(root, name)
        require(target.is_file() and sha(target) == expected, "Bundle evidence missing or changed: " + name)
    actual = set()
    for item in root.rglob("*"):
        require(not item.is_symlink(), "Bundle contains a symlink.")
        if item.is_file():
            name = item.relative_to(root).as_posix()
            if name not in {"proof.json", "bundle-manifest.json"}:
                actual.add(name)
    require(actual == set(files), "Portable bundle file inventory differs.")
    require(files["verifier/qwen_fixed_inference.py"] == sha(__file__), "Bundled verifier version differs.")
    index = read(relative_path(root, "input-index.json"))
    resolve_bundle_index(index, root)
    return manifest, index


def file_evidence(path, role, root):
    root = Path(root).resolve()
    path = Path(path).resolve()
    require(path.is_relative_to(root), "Evidence is outside the portable bundle.")
    name = path.relative_to(root).as_posix()
    target = relative_path(root, name)
    return {"path": name, "sha256": sha(target), "role": role}


def build_overlap_bundle(source_index, bundle):
    """Copy explicit source locators before computing an immutable portable proof."""
    bundle = Path(bundle)
    require(not bundle.exists(), "Portable bundles are immutable; use a fresh directory.")
    runtime = source_index["fixed_runtime"]
    for phase in ("pilot", "main"):
        state = read(Path(source_index[phase + "_original"]) / "controller.json")
        require(state.get("status") == "complete_fixed_native_measurement",
                "Both original measurements must finish before bundling.")
    bundle.mkdir(parents=True)
    def copy_source(source, name):
        source = Path(source)
        require(source.exists() and not source.is_symlink(), "Source is absent or a symlink.")
        destination = relative_path(bundle, name)
        if source.is_dir():
            for item in source.rglob("*"):
                require(not item.is_symlink(), "Cannot stage symlinked evidence.")
            shutil.copytree(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    copied = {"measurement_wrapper": "runtime/fixed_native_measurement.py",
              "kernel_helper": "runtime/native_kernel_policy.py",
              "kernel_policy": "runtime/kernel-policy.json",
              "qualification": "runtime/qualification/qualification.json",
              "main_inputs": "inputs/main", "pilot_inputs": "inputs/pilot"}
    for key in ("measurement_wrapper", "kernel_helper", "kernel_policy", "main_inputs", "pilot_inputs"):
        copy_source(runtime[key], copied[key])
    qualification = Path(runtime["qualification"])
    require(qualification.name == "qualification.json", "Qualification receipt must have its explicit bundled name.")
    copy_source(qualification.parent, "runtime/qualification")
    copy_source(source_index["controller_source"], "controller-source.py")
    copy_source(source_index["pilot_original"], "originals/pilot")
    copy_source(source_index["main_original"], "originals/main")
    copy_source(__file__, "verifier/qwen_fixed_inference.py")
    index = {"fixed_runtime": copied, "controller_source": "controller-source.py",
             "pilot_original": "originals/pilot", "main_original": "originals/main"}
    write_new(bundle / "input-index.json", index)
    files = {path.relative_to(bundle).as_posix(): sha(path)
             for path in sorted(bundle.rglob("*")) if path.is_file()}
    write_new(bundle / "bundle-manifest.json", {"schema": 1, "kind": BUNDLE_KIND, "files": files})
    proof_path = bundle / "proof.json"
    write_new(proof_path, prove_original_overlap(index, bundle_root=bundle))
    return proof_path


def prove_original_overlap(index, *, bundle_root):
    """Run only after both new fixed original panels are complete; controls only."""
    bundle_root = Path(bundle_root).resolve()
    _, stored_index = validate_bundle(bundle_root)
    require(index == stored_index, "Proof index differs from the bundled index.")
    serialized_index = index
    index = resolve_bundle_index(index, bundle_root)
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        bound, policy, _ = load_runtime(index["fixed_runtime"])
    finally:
        sys.dont_write_bytecode = old_bytecode
    records, panels, evidence, identities = {}, {}, [], {}
    controller_source = Path(index["controller_source"])
    controller_sha = sha(controller_source)
    evidence.append(file_evidence(controller_source, "controller_source", bundle_root))
    for phase, slot in (("pilot", "a"), ("main", "b")):
        root = Path(index[phase + "_original"])
        inputs = Path(index["fixed_runtime"][phase + "_inputs"])
        controller = read(root / "controller.json")
        require(controller["status"] == "complete_fixed_native_measurement"
                and controller["phase"] == phase + "-original" and controller["slot"] == slot
                and controller["model_label"] == "original" and controller["controller_sha256"] == controller_sha
                and controller["packet_manifest_sha256"] == bound["overlays"][phase]["manifest_sha256"]
                and controller["wrapper_sha256"] == WRAPPER_SHA
                and controller["qualification_sha256"] == QUALIFICATION_SHA,
                "Require the new fixed original controllers on distinct A/B nodes.")
        receipts, tasks, identities[phase] = panel_receipts(root, "original", inputs, bound, policy, phase=phase)
        by_shard = {r["shard"]: r for r in receipts}
        require(len(controller["receipts"]) == len(receipts) and
                {r["shard"] for r in controller["receipts"]} == set(by_shard), "Controller shard coverage differs.")
        for item in controller["receipts"]:
            own = by_shard[item["shard"]]
            require(item["native_completion_sha256"] == own["native_completion_sha256"]
                    and item["kernel_policy_completion_sha256"] == own["fixed_sidecar_sha256"],
                    "Controller does not bind completed fixed shards.")
        evidence.append(file_evidence(root / "controller.json", phase + "_controller", bundle_root))
        for name in ("manifest.json", "protocol.json", "tasks.jsonl"):
            evidence.append(file_evidence(inputs / name, phase + "_input", bundle_root))
        for folder in sorted(root.glob("shard-*")):
            if not folder.is_dir():
                continue
            for name in ("metadata.json", "complete.json", "predictions.jsonl", "native-kernel-policy-start.json",
                         "native-kernel-policy-complete.json"):
                evidence.append(file_evidence(folder / name, phase + "_fixed_shard", bundle_root))
        panels[phase] = {t["task_id"]: t for t in tasks}
        records[phase] = {"slot": slot, "controller_sha256": sha(root / "controller.json"),
                          "manifest_sha256": bound["overlays"][phase]["manifest_sha256"], "shards": receipts}
    require(identities["pilot"] == identities["main"], "Original model file identities differ across nodes.")
    shared = set(panels["pilot"]) & set(panels["main"])
    require(len(shared) == 912 and Counter(panels["pilot"][tid]["task"] for tid in shared) == OVERLAP_COUNTS,
            "Shared controls differ from the fixed 912-case population.")
    require(all(panels["pilot"][tid] == panels["main"][tid] for tid in shared), "Shared task specifications differ.")
    row_hashes = {}
    for phase in ("pilot", "main"):
        values = {}
        for path in sorted(Path(index[phase + "_original"]).glob("shard-*/predictions.jsonl")):
            for line in path.open():
                row = json.loads(line)
                tid = row["task_id"]
                if tid not in shared:
                    continue
                require(tid not in values, "Duplicate original control row.")
                values[tid] = digest({key: row[key] for key in COMPARE_FIELDS})
        require(set(values) == shared, "Incomplete original shared controls.")
        row_hashes[phase] = values
    require(row_hashes["pilot"] == row_hashes["main"], "Fixed original shared-control raw fields differ.")
    return {"schema": 2, "kind": "fixed_native_original_overlap", "status": OVERLAP_STATUS,
        "bundle_kind": BUNDLE_KIND, "bundle_manifest_sha256": sha(bundle_root / "bundle-manifest.json"),
        "producer_sha256": sha(__file__), "policy_sha256": KERNEL_POLICY_SHA,
        "helper_sha256": HELPER_SHA, "wrapper_sha256": WRAPPER_SHA,
        "qualification_sha256": QUALIFICATION_SHA, "shared_controls": 912,
        "control_counts": OVERLAP_COUNTS, "fields_compared_exactly": list(COMPARE_FIELDS),
        "cross_node_overlap_pending": False, "nodes": records,
        "original_model_identity_sha256": identities["pilot"],
        "control_hashes": [{"task_id": tid, "task": panels["pilot"][tid]["task"],
                            "pilot_sha256": row_hashes["pilot"][tid], "main_sha256": row_hashes["main"][tid]}
                           for tid in sorted(shared)], "evidence_files": evidence,
        "main_noncontrol_outcomes_analyzed": False, "input_index": serialized_index}


def validate_original_overlap(path, expected_sha=None):
    path = Path(path)
    require(path.name == "proof.json" and path.is_file() and not path.is_symlink(),
            "Use the explicit proof.json within its portable bundle.")
    bundle_root = path.parent.resolve()
    if expected_sha is not None:
        require(sha(path) == expected_sha, "Fixed original overlap proof hash differs.")
    proof = read(path)
    require(proof.get("schema") == 2 and proof.get("kind") == "fixed_native_original_overlap"
            and proof.get("status") == OVERLAP_STATUS and proof.get("producer_sha256") == sha(__file__),
            "Require a new proof produced by the fixed-original overlap verifier; old reports are inadmissible.")
    require(proof.get("bundle_kind") == BUNDLE_KIND, "Absolute-path overlap proofs are inadmissible.")
    _, bundled_index = validate_bundle(bundle_root, proof["bundle_manifest_sha256"])
    require(proof["input_index"] == bundled_index, "Proof and portable index differ.")
    for name, expected in (("policy_sha256", KERNEL_POLICY_SHA), ("helper_sha256", HELPER_SHA),
                           ("wrapper_sha256", WRAPPER_SHA), ("qualification_sha256", QUALIFICATION_SHA)):
        require(proof.get(name) == expected, "Overlap proof has another numerical policy.")
    require(proof["shared_controls"] == 912 and proof["control_counts"] == OVERLAP_COUNTS
            and proof["fields_compared_exactly"] == list(COMPARE_FIELDS)
            and proof["cross_node_overlap_pending"] is False
            and proof["main_noncontrol_outcomes_analyzed"] is False, "Wrong fixed overlap scope.")
    hashes = proof["control_hashes"]
    require(len(hashes) == len({v["task_id"] for v in hashes}) == 912
            and Counter(v["task"] for v in hashes) == OVERLAP_COUNTS
            and all(v["pilot_sha256"] == v["main_sha256"] for v in hashes), "Shared control hashes differ.")
    for phase, slot, manifest_sha in (("pilot", "a", PILOT_MANIFEST_SHA), ("main", "b", MAIN_MANIFEST_SHA)):
        node = proof["nodes"][phase]
        require(node["slot"] == slot and node["manifest_sha256"] == manifest_sha and node["shards"],
                "Overlap did not use the new fixed panels on distinct nodes.")
    roles = Counter()
    for item in proof["evidence_files"]:
        evidence_path = relative_path(bundle_root, item["path"])
        require(evidence_path.is_file() and sha(evidence_path) == item["sha256"],
                "Overlap evidence missing or changed: " + item["role"])
        roles[item["role"]] += 1
    require(roles["controller_source"] == roles["pilot_controller"] == roles["main_controller"] == 1
            and roles["pilot_fixed_shard"] > 0 and roles["main_fixed_shard"] > 0,
            "Overlap proof lacks controller or fixed-shard evidence.")
    require(prove_original_overlap(proof["input_index"], bundle_root=bundle_root) == proof,
            "Fixed original overlap proof does not reproduce from its complete bound inputs.")
    return {"status": OVERLAP_STATUS, "sha256": sha(path), "shared_controls": 912,
            "evidence_files_verified": sum(roles.values()), "cross_node_overlap_pending": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--input-index", type=Path, required=True)
    build.add_argument("--bundle", type=Path, required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--proof", type=Path, required=True)
    verify.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    if args.command == "build":
        path = build_overlap_bundle(read(args.input_index), args.bundle)
        result = validate_original_overlap(path, sha(path))
    else:
        result = validate_original_overlap(args.proof, args.expected_sha256)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
