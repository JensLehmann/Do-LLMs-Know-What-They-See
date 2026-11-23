"""Reviewed full-checkpoint isolation gate with native numerical-shape controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .qwen_chat import MODEL_ID, MODEL_REVISION
from .qwen_checkpoint_diagnose import main as diagnose


NUMERICAL_POLICY = {
    "allow_tf32": False,
    "allow_bf16_reduced_precision_reduction": True,
    "attention_implementation": "sdpa",
    "sdpa_backend_policy": "automatic",
}
STATUS = "passed_full_checkpoint_document_isolation_v2"
THRESHOLDS = {"max_absolute_logit_error": 0.125, "max_relative_l2_logit_error": 0.005,
              "max_gradient_relative_l2": 0.03, "isolation_max_absolute": 0.0}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_diagnostic(report):
    """Return all failures; never silently reinterpret a failed control."""
    failures = []
    if report["numerical_policy"] != NUMERICAL_POLICY:
        failures.append("Numerical policy differs from frozen native inference.")
    if report["revision"] != MODEL_REVISION:
        failures.append("Model revision differs.")
    if len(report["loaded_checkpoint_weight_samples"]) != 4 or not all(
        row["exact"] for row in report["loaded_checkpoint_weight_samples"]
    ):
        failures.append("Official checkpoint sample mismatch.")
    rendering = report["rendering"]
    if (
        not rendering["answer_prefix_string_parity"]
        or not rendering["string_tokenizer_parity"]
        or rendering["chat_template_kwargs"]["enable_thinking"] is not False
    ):
        failures.append("Non-thinking rendering parity failed.")
    block = report["actual_training_block"]
    if not block or block["sequence_length"] != 2048 or block["padding_tokens"] <= 0:
        failures.append("Missing actual2048-token block control.")
    comparisons = [
        ("short_fused_vs_split", report["fused_vs_split_shape_matched"]["logits"]),
    ]
    if block:
        comparisons.append(("actual_block_fused_vs_split", block["fused_vs_split"]["logits"]))
    for name, value in comparisons:
        if (
            not all(math.isfinite(x) for x in value.values())
            or value["max_absolute"] > THRESHOLDS["max_absolute_logit_error"]
            or value["relative_l2"] > THRESHOLDS["max_relative_l2_logit_error"]
        ):
            failures.append(name + " exceeds unchanged functional-parity ceilings.")
    zero_controls = {
        "native_passthrough": report["native_passthrough_after_adapter"]["logits"]["max_absolute"],
        "short_document_perturbation": report["last_document_after_first_document_perturbation"]["max_absolute"],
    }
    if block:
        zero_controls["actual_block_perturbation"] = block["later_documents_after_first_document_perturbation"]["max_absolute"]
    gradients = report["full_model_activation_gradient_checks"]
    if not gradients:
        failures.append("Missing full-model activation-gradient controls.")
    else:
        zero_controls["fused_inactive_gradient"] = gradients["fused_outside_loss_document_max_absolute"]
        zero_controls["split_inactive_gradient"] = gradients["split_outside_loss_document_max_absolute"]
        value = gradients["fused_vs_split"]["relative_l2"]
        if not math.isfinite(value) or value > THRESHOLDS["max_gradient_relative_l2"]:
            failures.append("Full-model input-gradient parity exceeds the unchanged .03 ceiling.")
    for name, value in zero_controls.items():
        if value != 0:
            failures.append(name + " must be exactly zero.")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-probe-json", type=Path, required=True)
    parser.add_argument("--original-failure-log", type=Path, required=True)
    parser.add_argument("--original-failure-status", type=Path, required=True)
    args = parser.parse_args()
    diagnostic_path = args.output.with_name(args.output.stem + "-diagnostic.json")
    if args.output.exists() or diagnostic_path.exists():
        raise SystemExit("Use fresh gate and diagnostic outputs.")
    prior = json.loads(args.original_failure_status.read_text())
    if prior["status"] != "failed_full_checkpoint":
        raise SystemExit("Bind the preserved original failed checkpoint comparison.")
    report = diagnose([
        "--model", args.model, "--output", str(diagnostic_path),
        "--activation-gradient-checks", "--block-probe-json", str(args.block_probe_json),
    ])
    failures = validate_diagnostic(report)
    original = report["fused_vs_native_separate"]["logits"]
    original_pass = (
        original["max_absolute"] <= THRESHOLDS["max_absolute_logit_error"]
        and original["relative_l2"] <= THRESHOLDS["max_relative_l2_logit_error"]
    )
    result = {
        "schema": 2, "gate": "qwen_full_checkpoint_document_isolation_v2",
        "status": STATUS if not failures else "failed_full_checkpoint_document_isolation_v2",
        "failures": failures, "model": MODEL_ID, "revision": MODEL_REVISION,
        "adapter_sha256": file_sha(Path(__file__).with_name("qwen_packing.py")),
        "gate_source_sha256": file_sha(__file__),
        "diagnostic_source_sha256": report["diagnostic_sha256"],
        "diagnostic_file_sha256": file_sha(diagnostic_path),
        "diagnostic_path": str(diagnostic_path),
        "numerical_policy": report["numerical_policy"], "thresholds": THRESHOLDS,
        "rendering": report["rendering"],
        "short_fused_vs_split": report["fused_vs_split_shape_matched"]["logits"],
        "actual_training_block": report["actual_training_block"],
        "full_model_activation_gradient_checks": report["full_model_activation_gradient_checks"],
        "native_passthrough": report["native_passthrough_after_adapter"]["logits"],
        "short_document_perturbation": report["last_document_after_first_document_perturbation"],
        "original_short_vs_packed_comparison": {
            "status": "passes_original_ceilings" if original_pass else "fails_original_ceilings",
            **original,
            "interpretation": "Native numerical shape sensitivity; not relabeled as adapter correctness.",
        },
        "native_padding_controls": [x["logits"] for x in report["native_independent_vs_native_right_padded"]],
        "original_failed_attempt": {
            "status_sha256": file_sha(args.original_failure_status),
            "log_sha256": file_sha(args.original_failure_log),
            "status": prior["status"],
        },
        "scope": "Full-weight document-isolation functions; training also requires the independently passed tiny parameter-gradient/checkpointing gate.",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "failures": failures, "output": str(args.output)}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
