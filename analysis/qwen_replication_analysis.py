"""Prospective Qwen replication analysis; independent of the inference runtime.

Run from the base source, with numpy/scipy. The plan command reads inputs and
existing OLMo receipts only. Analysis requires all seven Qwen checkpoints.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from datetime import datetime, timezone
import math
from pathlib import Path

import numpy as np

from analysis.expanded_report import control_statistics
from analysis.expanded_scoring import answer_content, unit_observation, verify_prediction
from analysis.expanded_statistics import COEFFICIENTS, NAMESPACE, holm_family, summarize
from analysis.familiarity_interface_report import controls_report as mapping_controls_report, unit_scores
from analysis.qwen_behavior import (
    MODEL_ID, REVISION, combine_option_scores, digest as qdigest, load_packet, validate_saved,
)
from analysis.review_measurements import add_measurements
from analysis.review_measurements_statistics import CONTRASTS, ReviewBootstrap, scalar_report
from analysis import qwen_fixed_inference as fixed_inference
from exposurelab.checkpoints import verify_model_files
from exposurelab.design import Design, Unit, assigned_cell, expected_counts, run_rotations
from exposurelab.io import atomic_json, digest, file_digest, read_json, read_jsonl, stable_seed, write_jsonl
from exposurelab.ledger import ExposureLedger
from exposurelab.metrics import normalize_answer
from exposurelab.provenance import environment_record
from exposurelab.qwen_checkpoint_gate_v2 import (
    NUMERICAL_POLICY, STATUS as FULL_GATE_STATUS, THRESHOLDS, validate_diagnostic,
)


PLAN_ID = "qwen-expanded16-replication-20261103-v5"
PRIOR_PLAN_ID = "qwen-expanded16-replication-20261103-v4"
PRIOR_PLAN_SHA256 = "13f99c28c5eb2101a14761a22cb7a0c3fefe80b1ec39f787a9b7309250a27863"
RANDOMIZATION_ID = "qwen-expanded16-replication-20261103-v1"
DERIVED_FLOAT_TOLERANCE = {"absolute": 1e-12, "relative": 1e-12}
SELECTED_TRAINING_SNAPSHOT = "aac7e84e809dc3b315db5a2f957180bd39112d1cb5bec6bc4a138c4553fa32b0"
SELECTED_TRAINING_ADAPTER = "92c739fef67470ea96616eef83dba095b47ed069bc392ba708190857c055565a"
SELECTED_TINY_GATE = "fcf85693d23e9b1e7782564f4a3389685d01586e62121e16d8f94beff560eb8e"
SELECTED_FULL_GATE = "b73acc3e908a41ed22a1c5d509168e88173ed6d4955f584c635018e527b21870"
SELECTED_INFERENCE_SOURCES = {
    "analysis/qwen_behavior.py": "02fefc61239555da88de4cf5e703864a390e14542631ddd963fbc5aa21d51352",
    "exposurelab/qwen_chat.py": "9a918661618f198c4c25e7384d8f0d9a7097569b41a74a46c6778baefdf7eb91",
    "exposurelab/qwen_packing.py": "a4415b157773d7fa54696065eac0faa0949a89879709fc041ff5640690fdcd2a",
}
TRAINING_RUNTIME_FILES = (
    "exposurelab/qwen_chat.py", "exposurelab/qwen_checkpoint_diagnose.py",
    "exposurelab/qwen_checkpoint_gate_v2.py", "exposurelab/qwen_packing.py",
    "exposurelab/qwen_packing_probe.py", "exposurelab/qwen_train_reference.py",
)
MODELS = ["original", *[f"run-{i:02d}" for i in range(6)]]
TASKS_SHA = "27f951efd347534741f89dc6d3f3e2362b51edfdd6557e65ff56d1d199b6813a"
PRIMARY = {"familiarity_entity": ("familiarity", "entity"),
           "familiarity_fact": ("familiarity", "fact"),
           "calibration_bias_entity": ("calibration_bias", "entity")}
METRICS = (
    "free_content", "free_strict", "free_alias", "plain_content", "plain_strict",
    "plain_alias", "choice_strict", "choice_content", "choice_short_strict",
    "choice_short_content", "short_minus_long", "plain_minus_name",
    "free_minus_choice", "familiarity", "familiarity_generated",
    "familiarity_valid_fraction", "familiarity_option_mass", "familiarity_entropy",
    "numeric_confidence", "numeric_valid", "coded_confidence", "coded_generated",
    "coded_valid", "coded_option_mass", "calibration_bias", "brier",
    "coded_calibration_bias", "coded_generated_bias", "coded_expected_brier",
    "coded_generated_brier", "numeric_minus_coded_expected",
    "abstained", "abstention_prompt_content_correct", "truth_designated",
    "truth_alternative_mean", "truth_designated_minus_alternative_expected",
    "truth_designated_generated", "truth_alternative_generated",
    "truth_designated_minus_alternative_generated",
    "truth_valid_fraction", "truth_option_mass", "choice_valid", "choice_short_valid",
)
INTERFACE_METRICS = (
    "direct", "coded", "paired_direct", "paired_coded", "paired_difference",
    "complete_six_difference", "direct_validity", "coded_validity", "paired_validity",
)
CROSS = {
    "familiarity_entity": ("familiarity", "entity"),
    "familiarity_fact": ("familiarity", "fact"),
    "calibration_bias_entity": ("calibration_bias", "entity"),
    "familiarity_acquisition": ("familiarity", "high_minus_zero"),
    "free_acquisition": ("free_content", "high_minus_zero"),
    "plain_acquisition": ("plain_content", "high_minus_zero"),
    "choice_acquisition": ("choice_strict", "high_minus_zero"),
    "free_choice_gap_change": ("free_minus_choice", "high_minus_zero"),
}
SOURCE_NAMES = (
    "analysis/qwen_replication_analysis.py", "analysis/qwen_behavior.py",
    "analysis/qwen_fixed_inference.py",
    "analysis/expanded_report.py", "analysis/expanded_scoring.py",
    "analysis/expanded_statistics.py", "analysis/expanded_inputs.py",
    "analysis/familiarity_interface.py", "analysis/familiarity_interface_report.py",
    "analysis/familiarity_interface_runtime.py",
    "analysis/review_measurements.py", "analysis/review_measurements_statistics.py",
    "analysis/followup_report.py", "analysis/development_followup.py",
    "exposurelab/design.py", "exposurelab/io.py", "exposurelab/ledger.py",
    "exposurelab/checkpoints.py", "exposurelab/metrics.py", "exposurelab/relations.py",
    "exposurelab/relation_expansion.py", "exposurelab/relation_schema.py", "exposurelab/provenance.py",
    "exposurelab/qwen_checkpoint_gate_v2.py", "exposurelab/qwen_checkpoint_diagnose.py",
    "exposurelab/qwen_packing.py", "exposurelab/qwen_packing_probe.py", "exposurelab/qwen_chat.py",
    "exposurelab/qwen_train_reference.py", "exposurelab/packing.py",
)
SEMANTIC_FILES = ("tasks.jsonl", "units.jsonl", "design.json", "smoke-tasks.jsonl")
STATISTICAL_FIELDS = (
    "model", "revision", "thinking", "design", "test_units", "tasks_per_checkpoint",
    "fixed_relations", "rotations", "models", "primary_tests", "primary_multiplicity",
    "cell_order", "contrast_coefficients", "secondary_metrics", "secondary_interface_metrics",
    "secondary_cross_model_contrasts", "bootstrap_draws", "bootstrap_unit_namespace",
    "cross_model_independent_run_seed", "semantic_files", "olmo_files",
)
UNCHANGED_PLAN_FIELDS = (*STATISTICAL_FIELDS, "outcome_policy", "derived_float_verification_policy")


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: file_digest(root/name) for name in SOURCE_NAMES}


def compare_plan_fields(previous, current):
    """A technical-identity amendment cannot change estimands or portability."""
    comparison = {key: {
        "prior_sha256": digest(previous[key]), "current_sha256": digest(current[key]),
        "unchanged": digest(previous[key]) == digest(current[key]),
    } for key in UNCHANGED_PLAN_FIELDS}
    if not all(item["unchanged"] for item in comparison.values()):
        changed = [key for key, item in comparison.items() if not item["unchanged"]]
        raise ValueError("Technical amendment changed protected plan fields: " + ", ".join(changed))
    return comparison


def verify_file_map(root, files, description):
    if any(file_digest(root/name) != expected for name, expected in files.items()):
        raise ValueError(description + " file bytes differ from their immutable manifest.")


def selected_runtime_binding(index):
    """Verify separate affine-training and ordinary-native inference sources."""
    source = Path(index["training_source"])
    snapshot_path = Path(index["training_source_snapshot"])
    snapshot = read_json(snapshot_path)
    if (snapshot["schema"] != 1 or snapshot["sha256"] != digest(snapshot["files"])
            or snapshot["sha256"] != SELECTED_TRAINING_SNAPSHOT):
        raise ValueError("Selected affine training snapshot differs.")
    verify_file_map(source, snapshot["files"], "Training snapshot")
    variant_path = source/"source-variant.json"
    variant = read_json(variant_path)
    if (variant["files_sha256"] != digest(variant["files"])
            or variant["kind"] != "balanced_chat" or variant["catalogue"] != "expanded16"):
        raise ValueError("Selected affine source variant differs.")
    verify_file_map(source, variant["files"], "Training variant")
    proof_path = Path(index["render_equivalence_proof"])
    proof = read_json(proof_path)
    if (proof["status"] != "render_and_tokenization_semantics_identical_training_runtime_changed"
            or proof["backend"] != "affine"
            or proof["training_source_variant_sha256"] != variant["files_sha256"]
            or any(proof[key] is not True for key in
                   ("templates_identical", "all_other_source_files_identical", "data_reused_without_modification"))):
        raise ValueError("Source-variant file-set identity or preserved-data proof differs.")
    runtime_sources = {name: file_digest(source/name) for name in TRAINING_RUNTIME_FILES}
    if runtime_sources["exposurelab/qwen_packing.py"] != SELECTED_TRAINING_ADAPTER:
        raise ValueError("Selected affine adapter differs.")
    entry = index["correctness_gates"]
    config = {
        "document_isolation_gate_sha256": file_digest(Path(entry["document_isolation_gate"])),
        "checkpoint_function_gate_sha256": file_digest(Path(entry["checkpoint_function_gate"])),
        "qwen_numerical_policy": NUMERICAL_POLICY,
    }
    if (config["document_isolation_gate_sha256"] != SELECTED_TINY_GATE
            or config["checkpoint_function_gate_sha256"] != SELECTED_FULL_GATE):
        raise ValueError("Require the selected affine qualification receipts.")
    qualification = gate_proof(entry, config, config, source)
    inference_source = Path(index["inference_source"])
    verify_file_map(inference_source, SELECTED_INFERENCE_SOURCES, "Native inference")
    fixed_binding, _, _ = fixed_inference.load_runtime(index["fixed_native_measurement"])
    return {
        "selected_training": {
            "implementation": "affine_aligned_packed",
            "runtime_sources": runtime_sources,
            "source_snapshot_sha256": snapshot["sha256"],
            "source_snapshot_file_sha256": file_digest(snapshot_path),
            "source_snapshot_files": snapshot["files"],
            "source_variant_file_sha256": file_digest(variant_path),
            "source_variant_files_sha256": variant["files_sha256"],
            "render_equivalence_proof_sha256": file_digest(proof_path),
            "data_source_variant_files_sha256": proof["data_source_variant_sha256"],
            "gate_receipts": qualification,
            "required_gate_config": config,
        },
        "selected_inference": {
            "runtime": "runtime-native-v1",
            "source_files": dict(SELECTED_INFERENCE_SOURCES),
            "document_isolation_adapter_installed": False,
            "evaluator_sha256": SELECTED_INFERENCE_SOURCES["analysis/qwen_behavior.py"],
            "fixed_kernel_measurement": fixed_binding,
            "interpretation": "Ordinary native model loading and generation; the affine training adapter is not installed.",
        },
    }


def verify_inference_binding(protocol, binding):
    if (binding["source_files"] != SELECTED_INFERENCE_SOURCES
            or binding["document_isolation_adapter_installed"] is not False
            or protocol["source_files"] != binding["source_files"]
            or protocol.get("native_kernel_measurement") != binding["fixed_kernel_measurement"]["overlays"]["main"]["binding"]):
        raise ValueError("Measured inference differs from the selected ordinary-native source.")


def verify_training_source_binding(source, binding, source_snapshot_sha256):
    if (binding["implementation"] != "affine_aligned_packed"
            or binding["source_snapshot_sha256"] != SELECTED_TRAINING_SNAPSHOT
            or source_snapshot_sha256 != binding["source_snapshot_sha256"]
            or binding["runtime_sources"]["exposurelab/qwen_packing.py"] != SELECTED_TRAINING_ADAPTER):
        raise ValueError("Training policy differs from the selected affine source.")
    verify_file_map(source, binding["runtime_sources"], "Selected training runtime")
    variant_path = source/"source-variant.json"
    variant = read_json(variant_path)
    if (file_digest(variant_path) != binding["source_variant_file_sha256"]
            or variant["files_sha256"] != binding["source_variant_files_sha256"]
            or variant["files_sha256"] != digest(variant["files"])):
        raise ValueError("Selected training source variant changed.")
    verify_file_map(source, variant["files"], "Selected training variant")


def frame(inputs):
    protocol, manifest = load_packet(inputs)
    if (protocol.get("study_phase", "main") != "main" or protocol["model"] != MODEL_ID
            or protocol["revision"] != REVISION or protocol["thinking"] is not False
            or manifest["files"]["tasks.jsonl"] != TASKS_SHA):
        raise ValueError("Require the unchanged, non-thinking main semantic packet.")
    raw = list(read_jsonl(inputs/"units.jsonl"))
    keys = {f.name for f in fields(Unit)}
    all_units = [Unit.from_dict({k: v for k, v in row.items() if k in keys}) for row in raw]
    spec = read_json(inputs/"design.json")
    design = Design.from_dict(spec["design"])
    if (len(all_units) != 3456 or design.seed != 20261026 or design.pair_dose != 16
            or run_rotations(design) != [1, 2, 5, 0, 4, 3]
            or digest([asdict(u) for u in all_units]) != spec["units_sha256"]):
        raise ValueError("Main units or six exposure rotations changed.")
    units = [u for u in all_units if u.split == "test"]
    if len(units) != 1728 or len({u.relation for u in units}) != 16:
        raise ValueError("Require the complete fixed 1,728-unit, sixteen-relation test frame.")
    if set(Counter((u.relation, u.base_cell) for u in units).values()) != {18}:
        raise ValueError("Main test strata differ.")
    tasks = {t["task_id"]: t for t in read_jsonl(inputs/"tasks.jsonl")}
    if len(tasks) != 32692:
        raise ValueError("Require all main tasks, including both diagnostic interfaces.")
    return protocol, manifest, design, all_units, units, tasks


def legacy_row(task, row):
    """Bridge only the recorder schema, preserving the old stripped-response rule."""
    result = {**row, "response": row["response"].strip(), **row["scoring"]}
    # The old recorder left plain-answer correctness unset. The existing main
    # unit scorer separately computes it, so restore the exact legacy contract.
    result["correct"] = (
        result["response"] == task["correct"] if task.get("correct") is not None else
        normalize_answer(result["response"]) == normalize_answer(task["reference"])
        if task["task"] in ("answer_free", "abstention") else None
    )
    result["valid_label"] = result["response"] in task["options"] if task["options"] else None
    result["abstained"] = (
        normalize_answer(result["response"]) == "i don't know" if task["task"] == "abstention" else None)
    verify_prediction(task, result)
    return result


def derived_close(actual, expected):
    """Only recomputed continuous fields receive the declared libm tolerance."""
    if (isinstance(actual, bool) or not isinstance(actual, (int, float))
            or not math.isfinite(actual) or not math.isfinite(expected)
            or not math.isclose(actual, expected,
                                rel_tol=DERIVED_FLOAT_TOLERANCE["relative"],
                                abs_tol=DERIVED_FLOAT_TOLERANCE["absolute"])):
        raise ValueError("Recomputed derived float differs beyond the declared 1e-12 tolerance.")


def validate_saved_portable(task, row):
    """Validate raw records without changing them or the frozen native validator.

    Raw record hashes, task metadata, generated-response scoring and token event
    identities remain exact. Only values recomputed through exp/log can differ
    by the stated rounding tolerance. Use a temporary view for the original
    validator; downstream analysis retains the original recorded values.
    """
    adjustments = {"differing_derived_values": 0, "maximum_absolute_difference": 0.0}
    view = row
    if row["option_log_probabilities"]:
        if set(row["option_prefix_spellings"]) != set(task["options"]):
            raise ValueError("Raw token-event labels differ.")
        sequences, scores, events = {}, {}, []
        for label, spellings in row["option_prefix_spellings"].items():
            if not 1 <= len(spellings) <= 2:
                raise ValueError("Expected distinct bare and optionally space-prefixed token events.")
            sequences[label] = []
            for spelling in spellings:
                sequence = tuple(spelling["token_ids"])
                if not sequence or any(type(x) is not int or x < 0 for x in sequence):
                    raise ValueError("Raw prefix token IDs must be nonempty nonnegative integer sequences.")
                sequences[label].append(sequence)
                events.append(sequence)
                scores[sequence] = spelling["log_probability"]
        ordered = sorted(events)
        if any(b[:len(a)] == a for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Raw prefix-token events collide or overlap.")
        derived = combine_option_scores(sequences, scores, task.get("option_values", {}))
        if derived["option_prefix_spellings"] != row["option_prefix_spellings"]:
            raise ValueError("Raw token IDs or stored spelling log probabilities changed.")
        for key in ("option_log_probabilities", "option_probabilities", "option_mass", "expected_score"):
            expected, actual = derived[key], row[key]
            if isinstance(expected, dict):
                if not isinstance(actual, dict) or set(actual) != set(expected):
                    raise ValueError("Derived-probability labels differ.")
                pairs = [(actual[k], expected[k]) for k in expected]
            elif expected is None:
                if actual is not None:
                    raise ValueError("Unexpected derived score.")
                pairs = []
            else:
                pairs = [(actual, expected)]
            for recorded, reconstructed in pairs:
                derived_close(recorded, reconstructed)
                adjustments["differing_derived_values"] += int(recorded != reconstructed)
                adjustments["maximum_absolute_difference"] = max(
                    adjustments["maximum_absolute_difference"], abs(recorded-reconstructed))
        view = {**row, **derived}
    validate_saved(task, view)
    return adjustments


def gate_proof(entry, config, required, source):
    """Bind passed gate v2 to its diagnostic, fixture and preserved failure files."""
    adapter_sha = file_digest(source/"exposurelab/qwen_packing.py")
    tiny_path, full_path = Path(entry["document_isolation_gate"]), Path(entry["checkpoint_function_gate"])
    tiny, full = read_json(tiny_path), read_json(full_path)
    for field, path, gate in (
            ("document_isolation_gate_sha256", tiny_path, tiny),
            ("checkpoint_function_gate_sha256", full_path, full)):
        if (gate["adapter_sha256"] != adapter_sha or gate["numerical_policy"] != NUMERICAL_POLICY
                or config[field] != file_digest(path) or required.get(field) != config[field]):
            raise ValueError("Gate receipt, numerical policy or final-training-policy binding differs.")
    if (config["qwen_numerical_policy"] != NUMERICAL_POLICY
            or required["qwen_numerical_policy"] != NUMERICAL_POLICY):
        raise ValueError("Training numerical policy differs from the qualified affine source.")
    if (tiny["status"] != "passed_tiny_model_forward_gradient_and_isolation"
            or tiny["gradient_checkpointing_tested"] is not True):
        raise ValueError("Require the passed tiny parameter-gradient/checkpointing gate.")
    if (full["schema"] != 2 or full["status"] != FULL_GATE_STATUS
            or full["gate"] != "qwen_full_checkpoint_document_isolation_v2"
            or full["model"] != MODEL_ID or full["revision"] != REVISION
            or full["failures"] != [] or full["thresholds"] != THRESHOLDS):
        raise ValueError("Require passed full gate v2; diagnostic-only output is not a gate.")
    for key, name in (("gate_source_sha256", "qwen_checkpoint_gate_v2.py"),
                      ("diagnostic_source_sha256", "qwen_checkpoint_diagnose.py")):
        if full[key] != file_digest(source/"exposurelab"/name):
            raise ValueError("Full-gate or diagnostic source differs from the trained source.")
        if full[key] != file_digest(Path(__file__).parents[1]/"exposurelab"/name):
            raise ValueError("Gate-validation implementation differs from the planned source.")
    diagnostic_path, fixture_path = Path(entry["checkpoint_function_diagnostic"]), Path(entry["block_probe_fixture"])
    diagnostic, fixture = read_json(diagnostic_path), read_json(fixture_path)
    if (full["diagnostic_file_sha256"] != file_digest(diagnostic_path)
            or diagnostic["status"] != "diagnostic_only_no_gate_override"
            or diagnostic["diagnostic_sha256"] != full["diagnostic_source_sha256"]
            or diagnostic["adapter_sha256"] != adapter_sha):
        raise ValueError("Full gate does not bind this exact diagnostic and source.")
    failures = validate_diagnostic(diagnostic)
    if failures:
        raise ValueError("Independent gate recomputation failed: " + "; ".join(failures))
    copied = {
        "numerical_policy": diagnostic["numerical_policy"],
        "rendering": diagnostic["rendering"],
        "short_fused_vs_split": diagnostic["fused_vs_split_shape_matched"]["logits"],
        "actual_training_block": diagnostic["actual_training_block"],
        "full_model_activation_gradient_checks": diagnostic["full_model_activation_gradient_checks"],
        "native_passthrough": diagnostic["native_passthrough_after_adapter"]["logits"],
        "short_document_perturbation": diagnostic["last_document_after_first_document_perturbation"],
        "native_padding_controls": [
            item["logits"] for item in diagnostic["native_independent_vs_native_right_padded"]],
    }
    if any(full[key] != expected for key, expected in copied.items()):
        raise ValueError("Gate summary differs from its underlying diagnostic content.")
    original = diagnostic["fused_vs_native_separate"]["logits"]
    original_pass = (original["max_absolute"] <= THRESHOLDS["max_absolute_logit_error"]
                     and original["relative_l2"] <= THRESHOLDS["max_relative_l2_logit_error"])
    original_summary = full["original_short_vs_packed_comparison"]
    if (any(original_summary[key] != value for key, value in original.items())
            or original_summary["status"] !=
            ("passes_original_ceilings" if original_pass else "fails_original_ceilings")):
        raise ValueError("Original numerical-shape comparison was altered or relabeled.")
    block = diagnostic["actual_training_block"]
    pack = fixture["pack"]
    if (block["fixture_sha256"] != file_digest(fixture_path)
            or block["fixture_provenance"] != {k: v for k, v in fixture.items() if k != "pack"}
            or len(pack["input_ids"]) != 2048 or len(pack["document_ids"]) != 2048
            or len(pack["position_ids"]) != 2048):
        raise ValueError("Actual 2048-token fixture is absent or differs from the diagnostic.")
    lengths, positions, previous, padding = [], [], None, False
    for document, position in zip(pack["document_ids"], pack["position_ids"], strict=True):
        if document < 0:
            padding = True
            continue
        if padding:
            raise ValueError("Fixture padding is not confined to its right edge.")
        if document != previous:
            lengths.append(0)
            positions.append(document)
            previous = document
        if position != lengths[-1]:
            raise ValueError("Fixture positions do not reset at document boundaries.")
        lengths[-1] += 1
    if (len(set(positions)) != len(positions) or len(lengths) < 2 or len(set(lengths)) < 2
            or block["document_lengths"] != lengths or block["padding_tokens"] != 2048-sum(lengths)
            or block["padding_tokens"] <= 0):
        raise ValueError("Fixture lacks the required unequal documents and right padding.")
    gradients = diagnostic["full_model_activation_gradient_checks"]
    if gradients["frozen_parameter_count"] <= 0 or gradients["loss_document"] != 2:
        raise ValueError("Full-model activation-gradient evidence is incomplete.")
    prior_status, prior_log = Path(entry["original_failure_status"]), Path(entry["original_failure_log"])
    prior = read_json(prior_status)
    if (prior["status"] != "failed_full_checkpoint"
            or full["original_failed_attempt"] != {
                "status_sha256": file_digest(prior_status), "log_sha256": file_digest(prior_log),
                "status": prior["status"]}):
        raise ValueError("The original failed attempt is absent, changed or relabeled.")
    return {key: file_digest(path) for key, path in (
        ("tiny_gate_sha256", tiny_path), ("full_gate_sha256", full_path),
        ("diagnostic_sha256", diagnostic_path), ("block_fixture_sha256", fixture_path),
        ("original_failure_status_sha256", prior_status), ("original_failure_log_sha256", prior_log))}


def completion_proof(run, entry, policy, design, units, training_binding):
    """Qwen counterpart of expanded_inputs.verify_checkpoint; no model loading."""
    output, prepared = Path(entry["training"]), Path(entry["prepared"])
    mask_dir, source = Path(entry["reference_masks"]), Path(entry["source"])
    verify_training_source_binding(source, training_binding, policy["source_snapshot_sha256"])
    latest = read_json(output/"latest.json")
    checkpoint = Path(latest["checkpoint"])
    # Permit relocated evidence using only the recorded final directory name.
    if not checkpoint.exists():
        checkpoint = output/checkpoint.name
    if latest["status"] != "complete" or checkpoint.parent.resolve() != output.resolve():
        raise ValueError("Require a complete final checkpoint inside its run directory.")
    metadata = read_json(checkpoint/"metadata.json")
    provenance = read_json(output/"final-model/experiment-provenance.json")
    config = metadata["training_config"]
    prepared_manifest = read_json(prepared/"manifest.json")
    expected = expected_counts(design, units, run)
    run_policy = policy["runs"][f"run-{run:02d}"]
    required = {**policy["common_training_config"], **run_policy["training_config"]}
    if any(required.get(key) != value
           for key, value in training_binding["required_gate_config"].items()):
        raise ValueError("Training policy uses different qualification receipts or numerical settings.")
    policy_fields = {
        "total_packs", "learning_rate", "microbatch_packs", "world_size", "block_size",
        "warmup_fraction", "reference_kl_coefficient", "reference_kl_direction",
        "reference_kl_temperature", "reference_kl_chunk_size", "reference_dtype",
        "reference_parameter_layout", "master_parameter_dtype", "forward_dtype",
        "optimizer_foreach", "document_isolation_gate_sha256", "checkpoint_function_gate_sha256",
        "qwen_numerical_policy",
    }
    if not policy_fields <= set(required):
        raise ValueError("Frozen training policy omits a required numerical/runtime setting.")
    required.update(model=MODEL_ID, revision=REVISION, seed=2026110300+run,
                    reference_model=MODEL_ID, reference_revision=REVISION,
                    reference_trainable_parameters=0, qwen_document_isolation_mode="fused",
                    document_attention="block_diagonal_full_attention_document_reset_deltanet",
                    global_batch_packs=32, background_only=False)
    if (metadata["status"] != "complete" or provenance["status"] != "complete"
            or provenance["training_config"] != config
            or any(config.get(k) != v for k, v in required.items())
            or prepared_manifest["run"] != run
            or prepared_manifest["expected_counts"] != expected
            or config["prepared_manifest_sha256"] != digest(prepared_manifest)):
        raise ValueError("Completed training differs from its frozen policy or assignment.")
    snapshot = read_json(output/"source-snapshot.json")
    if (snapshot["sha256"] != digest(snapshot["files"])
            or snapshot["sha256"] != policy["source_snapshot_sha256"]
            or snapshot["files"] != training_binding["source_snapshot_files"]
            or config["source_snapshot_sha256"] != snapshot["sha256"]
            or any(file_digest(source/name) != sha for name, sha in snapshot["files"].items())):
        raise ValueError("Training source snapshot changed.")
    mask = read_json(mask_dir/"manifest.json")
    if (config["reference_mask_manifest_sha256"] != file_digest(mask_dir/"manifest.json")
            or mask["status"] != "reference_masks_verified_not_trained"
            or mask["packed_input_sha256"] != prepared_manifest["packs_sha256"]
            or mask["prepared_manifest_sha256"] != file_digest(prepared/"manifest.json")
            or mask["spans_sha256"] != file_digest(mask_dir/"spans.jsonl")
            or mask["input_packs_unchanged"] is not True):
        raise ValueError("Reference mask identity differs.")
    correctness_gates = gate_proof(entry, config, required, source)
    state = read_json(checkpoint/"ledger.json")
    ledger = ExposureLedger.from_state(state, prepared_manifest["packs_sha256"])
    ledger.assert_complete(expected)
    total = required["total_packs"]
    if (total % 32 or ledger.next_pack != total or ledger.next_update != total//32
            or provenance["ledger_sha256"] != digest(state)
            or provenance["committed_passages"] != expected["passages"]):
        raise ValueError("Final optimizer consumption or ledger binding differs.")
    reference = read_json(output/"reference-sharding-validation.json")
    if reference["status"] != "passed" or reference["maximum_logit_difference"] != 0:
        raise ValueError("Reference-sharding equality gate failed.")
    verify_model_files(output/"final-model", provenance["model_files_sha256"])
    return {"status": "weights_config_and_optimizer_ledger_verified", "run": run,
            "model_provenance_sha256": digest(provenance), "ledger_sha256": digest(state),
            "prepared_manifest_sha256": digest(prepared_manifest),
            "policy_sha256": digest(policy), "source_snapshot_sha256": snapshot["sha256"],
            "correctness_gate_bindings": correctness_gates}


def load_model(folder, label, inputs, protocol, manifest, tasks, proof=None):
    """Stream complete raw shards and retain only fields needed by the scorers."""
    rows, bindings, shards, declared, invariants = {}, [], set(), set(), set()
    for path in sorted(folder.glob("shard-*/metadata.json")):
        metadata = read_json(path)
        complete = read_json(path.parent/"complete.json")
        predictions = path.parent/"predictions.jsonl"
        shard, count = metadata["shard"], metadata["shards"]
        if (complete["status"] != "complete" or complete["panel"] != "measured"
                or metadata["panel"] != "measured" or metadata["study_phase"] != "main"
                or metadata["model_label"] != label
                or metadata["manifest_sha256"] != file_digest(inputs/"manifest.json")
                or metadata["tasks_sha256"] != manifest["files"]["tasks.jsonl"]
                or metadata["source_files"] != protocol["source_files"]
                or metadata["runtime"]["transformers"] != protocol["required_transformers"]
                or metadata["forward_dtype"] != "bfloat16" or metadata["tf32"] is not False
                or metadata["generation_use_cache"] is not True
                or metadata["raw_prefix_use_cache"] is not False
                or metadata["do_sample"] is not False
                or complete["metadata_sha256"] != file_digest(path)
                or complete["predictions_sha256"] != file_digest(predictions)
                or count <= 0 or not 0 <= shard < count or shard in shards):
            raise ValueError("Incomplete, changed or mixed Qwen measured shard.")
        identity = metadata["model_identity"]
        if label == "original":
            if identity.get("model") != MODEL_ID or identity.get("revision") != REVISION:
                raise ValueError("Original model identity differs.")
        elif (proof is None or identity["experiment_provenance_sha256"] != proof["model_provenance_sha256"]
              or identity["prepared_manifest_sha256"] != proof["prepared_manifest_sha256"]
              or identity["assignment"] != proof["run"]):
            raise ValueError("Evaluation does not match the verified training run.")
        invariants.add(digest({k: metadata[k] for k in (
            "model_identity", "source_files", "runtime", "forward_dtype", "tf32",
            "generation_use_cache", "generation_config", "rendering_audit")}))
        ids = list(tasks)[shard::count]
        if complete["tasks"] != len(ids) or metadata["task_ids_sha256"] != qdigest(ids):
            raise ValueError("Shard task assignment differs.")
        rounding = {"differing_derived_values": 0, "maximum_absolute_difference": 0.0}
        for tid, row in zip(ids, read_jsonl(predictions), strict=True):
            if (row["task_id"] != tid or row["model_label"] != label
                    or row["panel"] != "measured" or tid in rows):
                raise ValueError("Duplicate, reordered or mixed model result.")
            checked = validate_saved_portable(tasks[tid], row)
            rounding["differing_derived_values"] += checked["differing_derived_values"]
            rounding["maximum_absolute_difference"] = max(
                rounding["maximum_absolute_difference"], checked["maximum_absolute_difference"])
            rows[tid] = {k: v for k, v in row.items() if k not in (
                "rendered_prompt", "input_token_ids", "generated_token_ids")}
        shards.add(shard); declared.add(count)
        bindings.append({"shard": shard, "metadata_sha256": file_digest(path),
                         "predictions_sha256": file_digest(predictions),
                         "complete_sha256": file_digest(path.parent/"complete.json"),
                         "derived_float_verification": {**DERIVED_FLOAT_TOLERANCE, **rounding}})
    if (len(declared) != 1 or shards != set(range(next(iter(declared))))
            or len(invariants) != 1 or set(rows) != set(tasks)):
        raise ValueError("Require the complete measured panel and every declared shard.")
    return rows, bindings


def observations(units, tasks, rows):
    core = {tid: t for tid, t in tasks.items() if t["group"] == "core"}
    converted = {tid: legacy_row(t, rows[tid]) for tid, t in core.items()}
    by_unit = defaultdict(dict)
    direct_tasks = defaultdict(list)
    for tid, task in core.items():
        by_unit[task["unit_id"]][tid] = task
    for task in tasks.values():
        if task["task"] == "direct_category":
            direct_tasks[task["unit_id"]].append(task)
    panel, interface, profiles = [], {}, []
    for unit in units:
        base = unit_observation(unit, by_unit[unit.unit_id], converted)
        record, profile = add_measurements(unit, by_unit[unit.unit_id], converted, base)
        long_task = next(t for t in by_unit[unit.unit_id].values() if t["task"] == "answer_choice")
        short_task = tasks[long_task["task_id"]+":short-instruction"]
        short = rows[short_task["task_id"]]
        record.update(choice_short_strict=int(short["scoring"]["correct"]),
                      choice_short_valid=int(short["scoring"]["valid_label"]),
                      choice_short_content=answer_content(short["response"], short_task, unit)["correct"])
        record.update(short_minus_long=record["choice_short_strict"]-record["choice_strict"],
                      plain_minus_name=record["plain_content"]-record["free_content"],
                      free_minus_choice=record["free_content"]-record["choice_strict"])
        panel.append(record)
        profiles.append({"unit_id": unit.unit_id, **profile})
        if unit.unit_id in direct_tasks:
            pairs = []
            for task in direct_tasks[unit.unit_id]:
                old = converted[task["source_task_id"]]
                original_task = core[task["source_task_id"]]
                pairs.append({
                    "direct_score": rows[task["task_id"]]["scoring"]["generated_score"],
                    "coded_score": original_task["option_values"].get(old["response"]),
                })
            if len(pairs) != 6:
                raise ValueError("Direct-category unit requires the same six paired prompts.")
            interface[unit.unit_id] = unit_scores(pairs)
    controls = {tid: converted[tid] for tid, t in core.items() if t["task"] in (
        "frequency_control", "new_option_code", "new_supplied_name_to_code", "instruction_control")}
    return panel, interface, profiles, controls


def metric_array(panels, metric, labels=None):
    return np.array([[r[metric] for r in panels[label]] for label in (labels or MODELS)], dtype=float)


def cross_model(engine, left, right, coefficient):
    """Shared unit draws; independent training-run draws across model families."""
    left_cells, right_cells = engine.cells_for(left), engine.cells_for(right)
    left_result = engine.contrast(left_cells, coefficient)
    original_weights = engine.run_weights
    independent = np.random.default_rng(stable_seed(RANDOMIZATION_ID, "independent_olmo_runs"))
    try:
        engine.run_weights = independent.multinomial(6, np.full(6, 1/6), size=engine.draws)/6
        right_result = engine.contrast(right_cells, coefficient)
    finally:
        engine.run_weights = original_weights
    samples = left_result[1]-right_result[1]
    finite = np.isfinite(samples)
    point = left_result[0]-right_result[0]
    return {
        "estimate": float(point) if np.isfinite(point) else None,
        "status": "complete" if finite.all() and np.isfinite(point) else "incomplete_available_case_uncertainty",
        "descriptive_crossed_percentile_95": np.quantile(samples, [.025, .975]).tolist()
        if finite.all() and np.isfinite(point) else None,
        "qwen_run_estimates": [float(x) if np.isfinite(x) else None for x in left_result[2]],
        "olmo_run_estimates": [float(x) if np.isfinite(x) else None for x in right_result[2]],
        "failed_draws": int((~finite).sum()), "bootstrap_draws": engine.draws,
        "zero_bootstrap_variance": bool(finite.all() and np.ptp(samples) == 0),
        "scope": "Secondary model-family difference; shared units, independent six-run resamples; no p-value.",
    }


def metric_reports(engine, panels, metrics):
    report, arrays = {}, {}
    for metric in metrics:
        values = metric_array(panels, metric)
        arrays[metric] = values[1:]
        report[metric] = scalar_report(engine, values[1:], values[0])
        # scalar_report's historical label refers to one original checkpoint.
        report[metric]["original"] = report[metric].pop("original32B")
    return report, arrays


def bounds(engine, panels, names):
    output = {}
    for name in names:
        lower = engine.cells_for(metric_array(panels, name+"_lower")[1:])
        upper = engine.cells_for(metric_array(panels, name+"_upper")[1:])
        output[name] = {key: engine.bounds(lower, upper, coefficient)
                        for key, coefficient in {**COEFFICIENTS, **CONTRASTS}.items()}
    return output


def load_olmo(archive, plan, units):
    folder = archive/"expanded-analysis-v1"
    for name, sha in plan["olmo_files"].items():
        if file_digest(archive/name) != sha:
            raise ValueError("Frozen OLMo comparator changed.")
    complete = read_json(folder/"complete.json")
    if (complete["report_sha256"] != file_digest(folder/"report.json")
            or complete["observations_sha256"] != file_digest(folder/"unit-observations.jsonl")):
        raise ValueError("OLMo report/observation completion receipt differs.")
    saved = {(r["model"], r["unit_id"]): r for r in read_jsonl(folder/"unit-observations.jsonl")}
    if len(saved) != 12096:
        raise ValueError("Require one original and all six OLMo runs on the shared 1,728 facts.")
    panels = {name: [dict(saved[("original32B" if name == "original" else name, u.unit_id)])
                     for u in units] for name in MODELS}
    for rows in panels.values():
        for row in rows:
            row["free_minus_choice"] = row["free_content"]-row["choice_strict"]
    return panels


def distributions(tasks, rows, units, design, run):
    unit_map = {u.unit_id: u for u in units}
    groups = defaultdict(list)
    for tid, row in rows.items():
        task = tasks[tid]
        unit = unit_map.get(task["unit_id"])
        cell = assigned_cell(design, unit, run) if unit is not None and run is not None else None
        for scope, value in (("overall", "all"),
                             ("exposure_cell", str(cell) if cell is not None else "unassigned")):
            groups[(task["task"], scope, value)].append((task, row))
        if task["task"] in ("exposure", "direct_category"):
            stem = task.get("stem", int(task["task_id"].split(":w")[1].split(":")[0]))
            wording = task.get("assertion_wording", task["template"])
            groups[(task["task"], "stem_wording", f"{stem}:{wording}")].append((task, row))
    return [{
        "task": kind, "scope": scope, "value": value, "n": len(pairs),
        "category_counts": dict(Counter(
            task["options"].get(row["response"].strip(), "INVALID") if kind == "exposure" else
            row["scoring"]["category"] or "INVALID" for task, row in pairs))
        if kind in ("exposure", "direct_category") else None,
        "valid": sum(r["scoring"]["valid_label"] is True for r in group),
        "valid_denominator": sum(r["scoring"]["valid_label"] is not None for r in group),
        "correct": sum(r["scoring"]["correct"] is True for r in group),
        "correct_denominator": sum(r["scoring"]["correct"] is not None for r in group),
        "hit_token_cap": sum(r["hit_token_cap"] for r in group),
        "responses": dict(Counter(r["response"].strip() for r in group))
        if kind in ("exposure", "direct_category", "answer_choice", "answer_choice_short",
                    "mapping_category_to_letter", "mapping_letter_to_category") else None,
    } for (kind, scope, value), pairs in groups.items() for group in [[r for _, r in pairs]]]


def analyze(args):
    plan = read_json(args.plan)
    if source_hashes() != plan["analysis_source_sha256"]:
        raise ValueError("Analysis sources changed after plan freeze; create a disclosed amendment.")
    for name, sha in plan["semantic_files"].items():
        if file_digest(args.inputs/name) != sha:
            raise ValueError("Frozen semantic inputs changed.")
    protocol, manifest, design, all_units, units, tasks = frame(args.inputs)
    if protocol["status"] != "frozen_before_measured_inference":
        raise ValueError("Require frozen inference runtime.")
    verify_inference_binding(protocol, plan["technical_amendment"]["selected_inference"])
    if args.output.exists():
        raise FileExistsError("Reports are immutable; use a fresh output.")
    index = read_json(args.completion_index)
    policy_path = Path(index["training_policy"])
    policy = read_json(policy_path)
    if (policy["status"] != "frozen_before_main_training" or policy["analysis_plan_id"] != PLAN_ID
            or policy["analysis_plan_sha256"] != file_digest(args.plan)
            or policy["measured_input_manifest_sha256"] != file_digest(args.inputs/"manifest.json")):
        raise ValueError("Require prospective policy binding both the plan and final measured input packet.")
    if set(policy["runs"]) != set(MODELS[1:]):
        raise ValueError("Frozen policy must specify all six runs.")
    proofs = {f"run-{run:02d}": completion_proof(
        run, index["runs"][f"run-{run:02d}"], policy, design, all_units,
        plan["technical_amendment"]["selected_training"]) for run in range(6)}
    panels, interfaces, profiles, controls, bindings, displays, mapping_rows = {}, {}, {}, {}, {}, {}, {}
    for label in MODELS:
        rows, bindings[label] = load_model(
            args.results/label, label, args.inputs, protocol, manifest, tasks, proofs.get(label))
        panels[label], interfaces[label], profiles[label], controls[label] = observations(units, tasks, rows)
        displays[label] = distributions(tasks, rows, units, design, None if label == "original" else int(label[-2:]))
        mapping_rows["original32B" if label == "original" else label] = {
            tid: row for tid, row in rows.items() if tasks[tid]["task"].startswith("mapping_")}
    engine = ReviewBootstrap(design, units, draws=plan["bootstrap_draws"])
    metrics, arrays = metric_reports(engine, panels, METRICS)
    primary = {name: summarize(*engine.contrast(engine.cells_for(arrays[metric]), COEFFICIENTS[contrast]))
               for name, (metric, contrast) in PRIMARY.items()}
    subset = [u for u in units if u.unit_id in interfaces["original"]]
    if len(subset) != 384 or set(Counter((u.relation, u.base_cell) for u in subset).values()) != {4}:
        raise ValueError("Direct-category subset changed.")
    interface_panels = {label: [interfaces[label][u.unit_id] for u in subset] for label in MODELS}
    interface_engine = ReviewBootstrap(design, subset, draws=plan["bootstrap_draws"])
    interface_metrics, _ = metric_reports(interface_engine, interface_panels, INTERFACE_METRICS)
    control_bundle = {"tasks": tasks, "models": {
        ("original32B" if label == "original" else label): rows for label, rows in controls.items()}}
    control_report = control_statistics(control_bundle, plan["bootstrap_draws"])
    for family in control_report.values():
        family["summary"]["original"] = family["summary"].pop("original32B")
    mapping_report = mapping_controls_report(
        [t for t in tasks.values() if t["task"].startswith("mapping_")], mapping_rows, engine.run_weights)
    for item in mapping_report["summaries"]:
        if item["model"] == "original32B":
            item["model"] = "original"
    for item in mapping_report["accuracy_uncertainty"].values():
        item["models"]["original"] = item["models"].pop("original32B")
    olmo = load_olmo(args.olmo_archive, plan, units)
    cross = {name: cross_model(engine, arrays[metric], metric_array(olmo, metric)[1:], COEFFICIENTS[contrast])
             for name, (metric, contrast) in CROSS.items()}
    report = {
        "status": "complete_verified_qwen_replication", "plan_id": PLAN_ID,
        "plan_sha256": file_digest(args.plan), "model": MODEL_ID, "revision": REVISION,
        "thinking": False, "test_units": len(units), "fixed_relations": engine.relations,
        "models": MODELS, "primary_family": holm_family(primary),
        "secondary_metrics": metrics, "secondary_interface_metrics": interface_metrics,
        "full_cohort_missing_bounds": bounds(
            engine, panels, ("familiarity_generated", "calibration_bias", "brier", "coded_generated",
                             "truth_designated_generated", "truth_alternative_generated")),
        "interface_missing_bounds": bounds(
            interface_engine, interface_panels, ("direct", "coded", "difference")),
        "controls": control_report, "mapping_controls": mapping_report, "reporting_distributions": displays,
        "secondary_cross_model_qwen_minus_olmo": cross,
        "completion_proofs": proofs, "inference_bindings": bindings,
        "training_policy_sha256": file_digest(policy_path),
        "analysis_source_sha256": source_hashes(),
        "derived_float_verification_policy": DERIVED_FLOAT_TOLERANCE,
        "environment": environment_record(),
    }
    args.output.mkdir(parents=True)
    atomic_json(args.output/"report.json", report)
    write_jsonl(args.output/"unit-observations.jsonl",
                ({"model": label, **r} for label in MODELS for r in panels[label]))
    write_jsonl(args.output/"interface-unit-observations.jsonl",
                ({"model": label, "unit_id": u.unit_id, **interfaces[label][u.unit_id]}
                 for label in MODELS for u in subset))
    write_jsonl(args.output/"familiarity-profiles.jsonl",
                ({"model": label, **r} for label in MODELS for r in profiles[label]))
    atomic_json(args.output/"complete.json", {
        "status": report["status"], "report_sha256": file_digest(args.output/"report.json"),
        "primary_family_status": report["primary_family"]["status"],
        "unit_observations_sha256": file_digest(args.output/"unit-observations.jsonl"),
    })


def run_verified_analysis(args):
    """Technical preflight and provenance around the unchanged statistical body."""
    plan = read_json(args.plan)
    if source_hashes() != plan["analysis_source_sha256"]:
        raise ValueError("Analysis sources changed after the v5 plan was fixed.")
    index = read_json(args.completion_index)
    fixed_binding, policy, _ = fixed_inference.load_runtime(index["fixed_native_measurement"])
    if fixed_binding != plan["technical_amendment"]["selected_inference"]["fixed_kernel_measurement"]:
        raise ValueError("Analysis uses another fixed numerical qualification or overlay.")
    overlap = fixed_inference.validate_original_overlap(
        Path(index["fixed_original_overlap_proof"]), index["fixed_original_overlap_sha256"])
    sidecars = {}
    for label in MODELS:
        sidecars[label], _, _ = fixed_inference.panel_receipts(
            args.results/label, label, args.inputs, fixed_binding, policy, phase="main")
    overlap_proof = read_json(index["fixed_original_overlap_proof"])
    if overlap_proof["nodes"]["main"]["shards"] != sidecars["original"]:
        raise ValueError("Cross-node proof is not bound to this analysis's original checkpoint measurements.")
    analyze(args)
    provenance = {"schema": 1, "status": "all_fixed_inference_inputs_verified",
                  "fixed_runtime_binding": fixed_binding, "cross_node_overlap": overlap,
                  "fixed_shard_sidecars": sidecars,
                  "statistical_body_and_scoring_unchanged": True}
    atomic_json(args.output/"fixed-inference-validation.json", provenance)
    report = read_json(args.output/"report.json")
    report["fixed_inference_validation"] = provenance
    atomic_json(args.output/"report.json", report)
    complete = read_json(args.output/"complete.json")
    complete["report_sha256"] = file_digest(args.output/"report.json")
    complete["fixed_inference_validation_sha256"] = file_digest(args.output/"fixed-inference-validation.json")
    atomic_json(args.output/"complete.json", complete)


def make_plan(args):
    _, _, design, _, units, tasks = frame(args.inputs)
    comparison_path = args.output.with_name(args.output.stem+"-comparison.json")
    if args.output.exists() or comparison_path.exists():
        raise FileExistsError("Plan and comparison are immutable; use fresh versioned paths.")
    archive_files = ("expanded-analysis-v1/report.json", "expanded-analysis-v1/complete.json",
                     "expanded-analysis-v1/unit-observations.jsonl")
    value = {
        "schema": 5, "plan_id": PLAN_ID, "status": "technical_binding_before_qwen_main_training",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_ID, "revision": REVISION, "thinking": False,
        "design": asdict(design), "test_units": len(units), "tasks_per_checkpoint": len(tasks),
        "fixed_relations": sorted({u.relation for u in units}), "rotations": run_rotations(design),
        "models": MODELS, "primary_tests": PRIMARY, "primary_multiplicity": "two-sided Holm across three tests",
        "cell_order": list(design.cells), "contrast_coefficients": {
            name: values.tolist() for name, values in {**COEFFICIENTS, **CONTRASTS}.items()},
        "secondary_metrics": METRICS, "secondary_interface_metrics": INTERFACE_METRICS,
        "secondary_cross_model_contrasts": CROSS,
        "bootstrap_draws": 5000, "bootstrap_unit_namespace": NAMESPACE,
        "cross_model_independent_run_seed": stable_seed(RANDOMIZATION_ID, "independent_olmo_runs"),
        "semantic_files": {name: file_digest(args.inputs/name) for name in SEMANTIC_FILES},
        "readable_plan_sha256": file_digest(args.output.with_suffix(".md")),
        "olmo_files": {name: file_digest(args.olmo_archive/name) for name in archive_files},
        "analysis_source_sha256": source_hashes(),
        "derived_float_verification_policy": {
            **DERIVED_FLOAT_TOLERANCE,
            "fields": ["option_log_probabilities", "option_probabilities", "option_mass", "expected_score"],
            "raw_records_modified": False,
            "raw_hashes_tokens_categories_source_identities": "exact",
            "downstream_values": "retain recorded values after tolerance check",
        },
        "outcome_policy": [
            "Require original plus all six complete main checkpoints; no pilot or partial-run pooling.",
            "Replicate existing expected-category primary endpoint and conservative full-label answer scoring.",
            "Invalid answers are incorrect; invalid numeric/generated ratings are missing with full-cohort bounds.",
            "Secondary intervals are descriptive and pointwise; no equivalence margin, effect cutoff or selected-run reporting.",
            "Six prompts collapse within unit; shared stratified unit draws across runs, variants and model families.",
            "Relations are fixed; weight them equally without resampling relation identities.",
            "Cross-model run draws are independent; no paired-seed test or twelve-run degrees of freedom.",
            "Control failures remain outcomes; do not select or remove runs based on reporting/retention performance.",
            "Original is one checkpoint per family, never six independent baselines.",
            "No full-six-run OLMo short-prompt comparator exists; do not extrapolate the 96-case replay to that population.",
        ],
        "runtime_policy_binding": (
            "After technical/pilot qualification, freeze a training policy with this plan hash, final input "
            "manifest hash, source snapshot hash, exact common config and per-run config; no changes to estimands."),
    }
    previous = read_json(args.prior_plan)
    if previous["plan_id"] != PRIOR_PLAN_ID or file_digest(args.prior_plan) != PRIOR_PLAN_SHA256:
        raise ValueError("The technical amendment requires the exact unchanged v4 plan.")
    comparison = compare_plan_fields(previous, value)
    changes = {name: {
        "prior": previous["analysis_source_sha256"].get(name), "current": sha,
    } for name, sha in value["analysis_source_sha256"].items()
        if previous["analysis_source_sha256"].get(name) != sha}
    if set(changes) - {"analysis/qwen_replication_analysis.py", "analysis/qwen_fixed_inference.py"}:
        raise ValueError("Unplanned analysis or statistical dependency changed.")
    binding = selected_runtime_binding(read_json(args.runtime_binding_index))
    prior_binding = previous["technical_amendment"]
    current_inference = binding["selected_inference"]
    previous_inference = prior_binding["selected_inference"]
    strip_fixed = lambda value: {k: v for k, v in value.items() if k != "fixed_kernel_measurement"}
    strip_overlap_status = lambda value: {k: v for k, v in value.items() if k != "cross_node_overlap_status_required"}
    if (binding["selected_training"] != prior_binding["selected_training"]
            or strip_fixed(current_inference) != strip_fixed(previous_inference)
            or strip_overlap_status(current_inference["fixed_kernel_measurement"])
            != strip_overlap_status(previous_inference["fixed_kernel_measurement"])):
        raise ValueError("V5 may only change overlap-proof portability, not training or measurement identities.")
    audit = read_json(args.portability_audit)
    if (audit["status"] != "passed" or audit["frozen_outputs_edited"] is not False
            or audit["floating_point_rtol"] != DERIVED_FLOAT_TOLERANCE["relative"]
            or audit["floating_point_atol"] != DERIVED_FLOAT_TOLERANCE["absolute"]):
        raise ValueError("Portability audit does not support the declared narrow tolerance.")
    value["technical_amendment"] = {
        "prior_plan_id": previous["plan_id"], "prior_plan_sha256": file_digest(args.prior_plan),
        "statistical_fields_unchanged": list(STATISTICAL_FIELDS),
        "protected_fields_comparison": comparison,
        "all_protected_fields_unchanged": True,
        "analysis_source_changes": changes,
        "analysis_contract_checks_sha256": file_digest(
            Path(__file__).with_name("qwen_replication_analysis_checks.py")),
        "fixed_inference_contract_checks_sha256": file_digest(
            Path(__file__).with_name("qwen_fixed_inference_checks.py")),
        "overlap_portability_contract_checks_sha256": file_digest(
            Path(__file__).with_name("qwen_overlap_portability_checks.py")),
        "reason": "Make the fixed-original overlap proof self-contained and relocatable with explicit relative paths; preserve all identities, comparisons, training, scoring, statistics and float verification.",
        "required_analysis_entrypoint": "analysis.qwen_replication_analysis.run_verified_analysis",
        "fixed_original_overlap_status_required": fixed_inference.OVERLAP_STATUS,
        "runtime_binding_index_sha256": file_digest(args.runtime_binding_index),
        **binding,
        "full_gate_schema": 2, "full_gate_status": FULL_GATE_STATUS, "thresholds": THRESHOLDS,
        "numerical_policy": NUMERICAL_POLICY,
        "portability_audit_sha256": file_digest(args.portability_audit),
        "portability_audit": audit,
    }
    if (value["technical_amendment"]["portability_audit_sha256"]
            != previous["technical_amendment"]["portability_audit_sha256"]):
        raise ValueError("The technical identity update cannot replace the established portability audit.")
    atomic_json(args.output, value)
    atomic_json(comparison_path, {
        "status": "all_statistical_and_portability_fields_unchanged",
        "prior_plan_sha256": file_digest(args.prior_plan),
        "current_plan_sha256": file_digest(args.output),
        "fields": comparison, "analysis_source_changes": changes,
    })
    print(str(args.output))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "analyze"):
        parser = sub.add_parser(name)
        parser.add_argument("--inputs", type=Path, required=True)
        parser.add_argument("--olmo-archive", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        if name == "analyze":
            parser.add_argument("--plan", type=Path, required=True)
            parser.add_argument("--results", type=Path, required=True)
            parser.add_argument("--completion-index", type=Path, required=True)
        else:
            parser.add_argument("--prior-plan", type=Path, required=True)
            parser.add_argument("--runtime-binding-index", type=Path, required=True)
            parser.add_argument("--portability-audit", type=Path, required=True)
    args = p.parse_args()
    (make_plan if args.command == "plan" else run_verified_analysis)(args)


if __name__ == "__main__":
    main()
