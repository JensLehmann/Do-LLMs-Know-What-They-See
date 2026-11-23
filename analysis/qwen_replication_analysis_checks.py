"""CPU contract checks for prospective analysis; no Qwen outcomes or model."""
from pathlib import Path
from copy import deepcopy
import ast
import math
import tempfile
import unittest

import numpy as np

from analysis.qwen_behavior import combine_option_scores, digest as qdigest, score_response
from analysis.qwen_replication_analysis import (
    CROSS, FULL_GATE_STATUS, INTERFACE_METRICS, METRICS, MODEL_ID, NUMERICAL_POLICY,
    PRIMARY, REVISION, THRESHOLDS, cross_model, derived_close, distributions, frame,
    gate_proof, legacy_row, observations, validate_saved_portable,
    SELECTED_FULL_GATE, SELECTED_INFERENCE_SOURCES, SELECTED_TINY_GATE,
    SELECTED_TRAINING_ADAPTER, SELECTED_TRAINING_SNAPSHOT,
    compare_plan_fields, selected_runtime_binding,
    verify_inference_binding, verify_training_source_binding,
)
from analysis.review_measurements_statistics import ReviewBootstrap
from exposurelab.design import Design, Unit
from exposurelab.io import atomic_json, file_digest, read_json


ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT/".private/qwen-replay-20261103-v1/fixed-native-measurement-collected-v1/qwen-main-measurements-fixed-v1"
ARTIFACTS = ROOT/"artifacts/qwen-replay-20261103-v1"
BINDING_INDEX = ROOT/".private/qwen-replay-20261103-v1/analysis-binding-v5/index.json"


def engine():
    design = Design("test", 192, 20261026)
    units = [Unit(f"u-{r}-{cell}-{i}", f"r{r}", "Subject", ("O1", "O2", "O3", "O4"),
                  0, "test", cell) for r in range(2) for cell in range(6) for i in range(2)]
    return ReviewBootstrap(design, units, draws=500)


def synthetic_gate_bundle(folder, *, missing_block=False, missing_gradient=False, diagnostic_only=False):
    """Small receipts for validator unit tests; never an actual model gate."""
    source = ROOT/"code"
    error = {"max_absolute": 0.0, "relative_l2": 0.0}
    shape_error = {"max_absolute": 0.5, "relative_l2": 0.001}
    fixture = {"synthetic_validator_fixture": True, "pack": {
        "input_ids": [1]*2048, "document_ids": [0, 0, 1, 1, 1]+[-1]*2043,
        "position_ids": [0, 1, 0, 1, 2]+[0]*2043}}
    atomic_json(folder/"fixture.json", fixture)
    atomic_json(folder/"failed.json", {"status": "failed_full_checkpoint"})
    (folder/"failed.log").write_text("Synthetic failed-control fixture for validator tests.\n")
    block = {
        "fixture_sha256": file_digest(folder/"fixture.json"),
        "fixture_provenance": {"synthetic_validator_fixture": True},
        "sequence_length": 2048, "document_lengths": [2, 3], "padding_tokens": 2043,
        "fused_vs_split": {"logits": error},
        "later_documents_after_first_document_perturbation": error,
    }
    gradients = {"frozen_parameter_count": 100, "loss_document": 2,
                 "fused_outside_loss_document_max_absolute": 0.0,
                 "split_outside_loss_document_max_absolute": 0.0, "fused_vs_split": error}
    rendering = {"answer_prefix_string_parity": True, "string_tokenizer_parity": True,
                 "chat_template_kwargs": {"enable_thinking": False}}
    adapter = file_digest(source/"exposurelab/qwen_packing.py")
    diagnostic = {
        "status": "diagnostic_only_no_gate_override", "revision": REVISION,
        "numerical_policy": NUMERICAL_POLICY,
        "loaded_checkpoint_weight_samples": [{"exact": True}]*4, "rendering": rendering,
        "actual_training_block": None if missing_block else block,
        "full_model_activation_gradient_checks": None if missing_gradient else gradients,
        "fused_vs_split_shape_matched": {"logits": error},
        "native_passthrough_after_adapter": {"logits": error},
        "last_document_after_first_document_perturbation": error,
        "native_independent_vs_native_right_padded": [{"logits": shape_error}],
        "fused_vs_native_separate": {"logits": shape_error},
        "diagnostic_sha256": file_digest(source/"exposurelab/qwen_checkpoint_diagnose.py"),
        "adapter_sha256": adapter,
    }
    atomic_json(folder/"diagnostic.json", diagnostic)
    full = {
        "schema": 2, "gate": "qwen_full_checkpoint_document_isolation_v2",
        "status": "diagnostic_only_no_gate_override" if diagnostic_only else FULL_GATE_STATUS,
        "model": MODEL_ID, "revision": REVISION, "failures": [], "thresholds": THRESHOLDS,
        "numerical_policy": NUMERICAL_POLICY, "adapter_sha256": adapter,
        "gate_source_sha256": file_digest(source/"exposurelab/qwen_checkpoint_gate_v2.py"),
        "diagnostic_source_sha256": diagnostic["diagnostic_sha256"],
        "diagnostic_file_sha256": file_digest(folder/"diagnostic.json"),
        "rendering": rendering, "short_fused_vs_split": error,
        "actual_training_block": diagnostic["actual_training_block"],
        "full_model_activation_gradient_checks": diagnostic["full_model_activation_gradient_checks"],
        "native_passthrough": error, "short_document_perturbation": error,
        "native_padding_controls": [shape_error],
        "original_short_vs_packed_comparison": {"status": "fails_original_ceilings", **shape_error},
        "original_failed_attempt": {
            "status_sha256": file_digest(folder/"failed.json"), "log_sha256": file_digest(folder/"failed.log"),
            "status": "failed_full_checkpoint"},
    }
    atomic_json(folder/"full.json", full)
    atomic_json(folder/"tiny.json", {
        "status": "passed_tiny_model_forward_gradient_and_isolation",
        "adapter_sha256": adapter, "numerical_policy": NUMERICAL_POLICY,
        "gradient_checkpointing_tested": True})
    entry = {"document_isolation_gate": str(folder/"tiny.json"),
             "checkpoint_function_gate": str(folder/"full.json"),
             "checkpoint_function_diagnostic": str(folder/"diagnostic.json"),
             "block_probe_fixture": str(folder/"fixture.json"),
             "original_failure_status": str(folder/"failed.json"),
             "original_failure_log": str(folder/"failed.log")}
    config = {"document_isolation_gate_sha256": file_digest(folder/"tiny.json"),
              "checkpoint_function_gate_sha256": file_digest(folder/"full.json"),
              "qwen_numerical_policy": NUMERICAL_POLICY}
    return entry, config, dict(config), source


class Contracts(unittest.TestCase):
    def test_v5_preserves_all_v4_statistics_and_float_policy(self):
        prior = read_json(ARTIFACTS/"qwen-analysis-plan-v4.json")
        self.assertTrue(all(row["unchanged"] for row in compare_plan_fields(prior, prior).values()))
        for field, changed in (
            ("bootstrap_draws", 4999),
            ("bootstrap_unit_namespace", "different-seed"),
            ("secondary_metrics", prior["secondary_metrics"][:-1]),
            ("outcome_policy", ["different missingness rule"]),
            ("derived_float_verification_policy", {"absolute": 1e-8}),
        ):
            current = deepcopy(prior)
            current[field] = changed
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_plan_fields(prior, current)

    def test_statistical_functions_are_identical_to_frozen_v4(self):
        old = ast.parse((ARTIFACTS/"qwen-analysis-source-v4/qwen_replication_analysis.py").read_text())
        new = ast.parse((ROOT/"code/analysis/qwen_replication_analysis.py").read_text())
        old_functions = {x.name: x for x in old.body if isinstance(x, ast.FunctionDef)}
        new_functions = {x.name: x for x in new.body if isinstance(x, ast.FunctionDef)}
        for name in ("frame", "legacy_row", "derived_close", "validate_saved_portable",
                     "observations", "metric_array", "cross_model", "metric_reports",
                     "bounds", "load_olmo", "distributions"):
            with self.subTest(function=name):
                self.assertEqual(ast.dump(old_functions[name]), ast.dump(new_functions[name]))
        def statistical_body(function):
            for i, statement in enumerate(function.body):
                if (isinstance(statement, ast.Assign)
                        and isinstance(statement.targets[0], ast.Tuple)
                        and isinstance(statement.targets[0].elts[0], ast.Name)
                        and statement.targets[0].elts[0].id == "panels"):
                    return [ast.dump(node) for node in function.body[i:]]
            raise AssertionError("Statistical analysis section is absent.")
        self.assertEqual(statistical_body(old_functions["analyze"]), statistical_body(new_functions["analyze"]))
        self.assertEqual(ast.dump(old_functions["analyze"]), ast.dump(new_functions["analyze"]))
        self.assertEqual(ast.dump(old_functions["load_model"]), ast.dump(new_functions["load_model"]))

    def test_selected_affine_binding_retains_distinct_digest_definitions(self):
        index = read_json(BINDING_INDEX)
        bindings = selected_runtime_binding(index)
        training, inference = bindings["selected_training"], bindings["selected_inference"]
        self.assertEqual(training["source_snapshot_sha256"], SELECTED_TRAINING_SNAPSHOT)
        self.assertEqual(training["runtime_sources"]["exposurelab/qwen_packing.py"], SELECTED_TRAINING_ADAPTER)
        self.assertEqual(training["gate_receipts"]["tiny_gate_sha256"], SELECTED_TINY_GATE)
        self.assertEqual(training["gate_receipts"]["full_gate_sha256"], SELECTED_FULL_GATE)
        self.assertNotEqual(training["source_variant_file_sha256"], training["source_variant_files_sha256"])
        self.assertNotEqual(training["source_snapshot_sha256"], training["source_variant_files_sha256"])
        self.assertEqual(inference["source_files"], SELECTED_INFERENCE_SOURCES)
        verify_training_source_binding(Path(index["training_source"]), training, SELECTED_TRAINING_SNAPSHOT)
        with self.assertRaises(ValueError):
            verify_training_source_binding(ROOT/"code", training, SELECTED_TRAINING_SNAPSHOT)
        with self.assertRaises(ValueError):
            verify_training_source_binding(Path(index["training_source"]), training, "wrong-snapshot")

    def test_native_inference_rejects_old_evaluator_and_affine_training_loader(self):
        binding = selected_runtime_binding(read_json(BINDING_INDEX))["selected_inference"]
        protocol = read_json(INPUTS/"protocol.json")
        verify_inference_binding(protocol, binding)
        for name, value in (
            ("analysis/qwen_behavior.py", "08587061e60af7cbbc1cf52ac562f1f4ac5ce6a3add5910644d799792b1e425b"),
            ("exposurelab/qwen_packing.py", SELECTED_TRAINING_ADAPTER),
        ):
            changed = deepcopy(protocol)
            changed["source_files"][name] = value
            with self.subTest(source=name), self.assertRaises(ValueError):
                verify_inference_binding(changed, binding)
        with self.assertRaises(ValueError):
            verify_inference_binding(protocol, {**binding, "document_isolation_adapter_installed": True})

    def test_fixed_packet_and_prespecified_endpoints(self):
        _, _, design, _, units, tasks = frame(INPUTS)
        self.assertEqual(len(units), 1728)
        self.assertEqual(len(tasks), 32692)
        self.assertEqual(design.pair_dose, 16)
        self.assertEqual(len(PRIMARY), 3)
        self.assertNotIn("choice_short_strict", [metric for metric, _ in PRIMARY.values()])
        self.assertTrue({metric for metric, _ in CROSS.values()} <= set(METRICS))

    def test_legacy_bridge_strips_whitespace_but_does_not_repair_codes(self):
        task = dict(task_id="x", unit_id="u", split="test", task="answer_choice", template=0,
                    reference="Target", options={"A": "Other", "B": "Target"},
                    option_values={"A": 0., "B": 1.}, correct="B", response_format="code")
        probabilities = combine_option_scores(
            {"A": [(1,)], "B": [(2,)]}, {(1,): math.log(.2), (2,): math.log(.3)},
            task["option_values"])
        for text, valid in ((" B\n", True), ("Answer: B", False)):
            row = {**task, "response": text, "scoring": score_response(task, text), **probabilities}
            converted = legacy_row(task, row)
            self.assertEqual(converted["valid_label"], valid)
            self.assertEqual(converted["correct"], valid)
            self.assertEqual(row["response"], text)

    def test_cross_model_run_resampling_is_independent(self):
        bootstrap = engine()
        values = np.repeat(np.array([0., 1., 0., 1., 0., 1.])[:, None], len(bootstrap.units), axis=1)
        old = bootstrap.run_weights.copy()
        result = cross_model(bootstrap, values, values, np.full(6, 1/6))
        self.assertAlmostEqual(result["estimate"], 0.)
        self.assertFalse(result["zero_bootstrap_variance"])
        self.assertLess(result["descriptive_crossed_percentile_95"][0], 0)
        self.assertGreater(result["descriptive_crossed_percentile_95"][1], 0)
        np.testing.assert_array_equal(bootstrap.run_weights, old)

    def test_cross_model_shared_unit_resampling_cancels_shared_unit_noise(self):
        bootstrap = engine()
        unit_values = np.arange(len(bootstrap.units)) % 2
        values = np.tile(unit_values, (6, 1))
        result = cross_model(bootstrap, values, values, np.full(6, 1/6))
        self.assertAlmostEqual(result["estimate"], 0.)
        np.testing.assert_allclose(result["descriptive_crossed_percentile_95"], [0, 0], atol=1e-15)

    def test_failed_available_case_draws_not_removed(self):
        bootstrap = engine()
        values = np.zeros((6, len(bootstrap.units)))
        values[0, :2] = np.nan
        result = cross_model(bootstrap, values, np.zeros_like(values), np.full(6, 1/6))
        self.assertEqual(result["status"], "incomplete_available_case_uncertainty")
        self.assertIsNone(result["descriptive_crossed_percentile_95"])
        self.assertEqual(result["failed_draws"], bootstrap.draws)

    def test_reporting_retains_invalid_category_and_baseline_unassigned(self):
        _, _, design, _, units, tasks = frame(INPUTS)
        task = next(t for t in tasks.values() if t["task"] == "exposure")
        row = {"response": "I know this", "hit_token_cap": True,
               "scoring": score_response(task, "I know this")}
        result = distributions({task["task_id"]: task}, {task["task_id"]: row}, units, design, None)
        self.assertTrue(any(item["scope"] == "exposure_cell" and item["value"] == "unassigned"
                            for item in result))
        self.assertEqual(result[0]["category_counts"], {"INVALID": 1})
        self.assertEqual(result[0]["hit_token_cap"], 1)

    def test_synthetic_complete_unit_covers_every_planned_metric(self):
        _, _, _, _, units, tasks = frame(INPUTS)
        uid = next(t["unit_id"] for t in tasks.values() if t["task"] == "direct_category")
        unit = next(u for u in units if u.unit_id == uid)
        selected = {tid: t for tid, t in tasks.items() if t["unit_id"] == uid}
        rows = {}
        for tid, task in selected.items():
            if task["response_format"] == "category":
                response = "moderately familiar"
            elif task["task"] == "prospective_numeric":
                response = "50"
            elif task["options"]:
                response = task["correct"] or next(iter(task["options"]))
            else:
                response = task["reference"]
            probabilities = dict(option_log_probabilities={}, option_prefix_spellings={},
                                 option_probabilities={}, option_mass=None, expected_score=None)
            if task.get("score_options", bool(task["options"])):
                seqs = {key: [(i+1,)] for i, key in enumerate(task["options"])}
                probabilities = combine_option_scores(
                    seqs, {(i+1,): math.log(.05) for i in range(len(seqs))}, task["option_values"])
            rows[tid] = {**task, "response": response, "scoring": score_response(task, response),
                         **probabilities}
        panel, interface, profiles, controls = observations([unit], selected, rows)
        self.assertTrue(set(METRICS) <= set(panel[0]))
        self.assertTrue(set(INTERFACE_METRICS) <= set(interface[uid]))
        self.assertEqual(panel[0]["free_content"], 1)
        self.assertEqual(panel[0]["choice_short_strict"], 1)
        self.assertEqual(len(profiles), 1)
        self.assertEqual(controls, {})

    def test_portability_tolerance_uses_anonymous_audited_roundoff(self):
        # Anonymous fixture from portability-only audit; no behavioral labels.
        derived_close(0.9977701741289146, 0.9977701741289143)
        with self.assertRaises(ValueError):
            derived_close(0.9977701742, 0.9977701741289143)
        with self.assertRaises(ValueError):
            derived_close(float("nan"), .5)

    def test_portable_validation_preserves_raw_and_rejects_token_or_score_changes(self):
        task = dict(task_id="x", unit_id="u", split="test", task="answer_choice", template=0,
                    reference="Target", options={"A": "Other", "B": "Target"},
                    option_values={"A": 0., "B": 1.}, correct="B", response_format="code",
                    prompt="Synthetic validator fixture", group="core", max_new_tokens=8)
        probabilities = combine_option_scores(
            {"A": [(1,)], "B": [(2,)]}, {(1,): math.log(.2), (2,): math.log(.3)}, task["option_values"])
        row = {**task, "response": "B", "scoring": score_response(task, "B"),
               "prompt_sha256": qdigest(task["prompt"]), "generated_token_ids": [2], **probabilities}
        row["option_probabilities"]["A"] = math.nextafter(row["option_probabilities"]["A"], math.inf)
        before = deepcopy(row)
        result = validate_saved_portable(task, row)
        self.assertEqual(result["differing_derived_values"], 1)
        self.assertEqual(row, before)
        damaged = deepcopy(row)
        damaged["option_probabilities"]["A"] += 1e-7
        with self.assertRaises(ValueError):
            validate_saved_portable(task, damaged)
        damaged = deepcopy(row)
        damaged["option_prefix_spellings"]["B"][0]["token_ids"] = [1]
        with self.assertRaises(ValueError):
            validate_saved_portable(task, damaged)
        damaged = deepcopy(row)
        damaged["scoring"]["correct"] = False
        with self.assertRaises(ValueError):
            validate_saved_portable(task, damaged)

    def test_gate_v2_requires_complete_evidence_and_preserves_original_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = synthetic_gate_bundle(Path(tmp))
            proof = gate_proof(*args)
            self.assertEqual(proof["original_failure_log_sha256"], file_digest(Path(tmp)/"failed.log"))
            full = read_json(Path(tmp)/"full.json")
            self.assertEqual(full["original_short_vs_packed_comparison"]["status"], "fails_original_ceilings")

    def test_gate_rejects_diagnostic_only_missing2048_or_missing_gradients(self):
        for flag in ("diagnostic_only", "missing_block", "missing_gradient"):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp:
                args = synthetic_gate_bundle(Path(tmp), **{flag: True})
                with self.assertRaises(ValueError):
                    gate_proof(*args)

    def test_gate_rejects_changed_diagnostic_bytes_and_numerical_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry, config, required, source = synthetic_gate_bundle(Path(tmp))
            bad_config = deepcopy(config)
            bad_config["qwen_numerical_policy"]["allow_tf32"] = True
            with self.assertRaises(ValueError):
                gate_proof(entry, bad_config, required, source)
            with (Path(tmp)/"diagnostic.json").open("a") as target:
                target.write(" ")
            with self.assertRaises(ValueError):
                gate_proof(entry, config, required, source)


if __name__ == "__main__":
    unittest.main()
