"""Qualify unchanged native Qwen forwards and exact document-batch accounting."""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import inspect
import json
from pathlib import Path
import time

from .qwen_chat import MODEL_ID, MODEL_REVISION, rendering_receipt
from .qwen_native_batching import plan_update
from .qwen_packing import load_text_model
from .qwen_train_native import NUMERICAL_POLICY, native_tensors, plan_native_update
from .retention import replay_target_mask, weighted_objective


CONFIGS = [{"token_budget": 2048, "max_rows": 32},
           {"token_budget": 4096, "max_rows": 64}]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independently_check_tokens(packs, references, plan):
    expected, observed = {}, {}
    for offset, (pack, reference) in enumerate(zip(packs, references, strict=True)):
        mask = replay_target_mask(pack, reference["replay_spans"])
        for position, doc in enumerate(pack["document_ids"]):
            if doc >= 0:
                expected[offset, position] = (
                    pack["input_ids"][position], pack["labels"][position],
                    pack["position_ids"][position], mask[position],
                )
    for rank, batches in enumerate(plan):
        for batch in batches:
            for row, provenance in enumerate(batch["provenance"]):
                if provenance is None:
                    if (
                        any(x != -100 for x in batch["labels"][row])
                        or any(batch["reference_mask"][row])
                    ):
                        raise RuntimeError("Dummy row has objective targets.")
                    continue
                offset = provenance["pack_offset"]
                if offset % len(plan) != rank:
                    raise RuntimeError("Pack rank assignment changed.")
                for local, position in enumerate(range(provenance["start"], provenance["end"])):
                    key = offset, position
                    if key in observed:
                        raise RuntimeError("A source token was repeated.")
                    observed[key] = (
                        batch["input_ids"][row][local], batch["labels"][row][local],
                        batch["position_ids"][row][local], batch["reference_mask"][row][local],
                    )
    if observed != expected:
        raise RuntimeError("Native batching changed exact source-token coverage or targets.")
    return {
        "exact": True, "source_tokens": len(expected),
        "nll_tokens": sum(x[1] != -100 for x in expected.values()),
        "reference_tokens": sum(x[3] for x in expected.values()),
        "ranks": len(plan), "forward_counts": [len(x) for x in plan],
    }


def weighting_check():
    import torch

    results = []
    for include_replay in (True, False):
        x = torch.linspace(-.7, .9, 16, dtype=torch.float64, requires_grad=True)
        nll_counts = [3, 0, 7, 2, 0, 9, 1, 4, 12, 0, 6, 3, 1, 8, 0, 2]
        ref_counts = [1, 0, 3, 0, 0, 4, 0, 2, 5, 0, 1, 1, 0, 4, 0, 1]
        if not include_replay:
            ref_counts = [0] * len(ref_counts)
        nll_sums = [(x[i].square() + .1) * n for i, n in enumerate(nll_counts)]
        kl_sums = [(x[i].sin() + 1).square() * n for i, n in enumerate(ref_counts)]
        global_nll, global_ref = sum(nll_counts), sum(ref_counts)
        direct = sum(nll_sums) / global_nll
        if global_ref:
            direct = direct + 5 * sum(kl_sums) / global_ref
        accumulated = sum(
            weighted_objective(
                nll_sums[i] / n if n else x[i] * 0,
                n, kl_sums[i], global_nll_tokens=global_nll,
                global_replay_tokens=global_ref, coefficient=5, world_size=8,
            )
            for i, n in enumerate(nll_counts)
        ) / 8  # FSDP averages rank contributions.
        direct_gradient = torch.autograd.grad(direct, x, retain_graph=True)[0]
        accumulated_gradient = torch.autograd.grad(accumulated, x)[0]
        loss_error = float((direct - accumulated).detach().abs())
        gradient_error = float((direct_gradient - accumulated_gradient).abs().max())
        relative = float(
            torch.linalg.vector_norm(direct_gradient - accumulated_gradient)
            / torch.linalg.vector_norm(direct_gradient).clamp_min(1e-30)
        )
        if loss_error > 1e-12 or gradient_error > 1e-12 or relative > 1e-12:
            raise RuntimeError("Summed objective or FSDP-normalized gradient weighting differs.")
        results.append({
            "replay_present": include_replay, "loss_absolute_error": loss_error,
            "gradient_max_absolute_error": gradient_error,
            "gradient_relative_l2_error": relative,
        })
    return results


def native_method_check(model):
    checked = 0
    for module in model.modules():
        if type(module).__name__.startswith("Qwen3_5"):
            if (
                "forward" in module.__dict__
                or getattr(module.forward, "__func__", None) is not type(module).forward
                or any(key.startswith("_isolation_") for key in module.__dict__)
            ):
                raise RuntimeError("Qwen native forward was replaced or document-patched.")
            checked += 1
    if hasattr(model, "_document_isolation_mode"):
        raise RuntimeError("Packed document isolation must not be installed.")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--prior-packed-gate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh native-gate output.")
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import AutoTokenizer

    faulthandler.dump_traceback_later(120, repeat=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    started = time.monotonic()
    fixture = json.loads(args.fixture.read_text())
    prior = json.loads(args.prior_packed_gate.read_text())
    if prior["status"] != "failed_full_checkpoint_document_isolation_v2":
        raise RuntimeError("Bind the retained failed packed-adapter gate.")
    packs, references = fixture["packs"], fixture["reference_rows"]
    if (
        len(packs) != 32 or len(references) != 32
        or fixture["prepared_manifest"]["revision"] != MODEL_REVISION
        or fixture["prepared_manifest"]["model"] != MODEL_ID
    ):
        raise RuntimeError("Fixture must preserve the pinned model's first32-pack update.")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rendering = rendering_receipt(tokenizer)
    plans, coverage = [], []
    for config in CONFIGS:
        plan, summary = plan_native_update(
            packs, references, 8, **config,
            eos_id=tokenizer.eos_token_id, pad_id=tokenizer.pad_token_id,
        )
        if plan != plan_update(packs, references, 8, **config,
                               eos_id=tokenizer.eos_token_id, pad_id=tokenizer.pad_token_id):
            raise RuntimeError("Planner changed under the trainer's verification path.")
        coverage.append({
            "config": config, "summary": summary,
            "independent_token_check": independently_check_tokens(packs, references, plan),
        })
        plans.append(plan)
    weighting = weighting_check()
    print("cpu_coverage_and_weighting_passed", json.dumps(coverage), flush=True)

    multi = next(
        (batch for rank in plans[0] for batch in rank
         if len(batch["input_ids"]) >= 2
         and all(p is not None for p in batch["provenance"])
         and len({p["end"] - p["start"] for p in batch["provenance"]}) > 1
         and any(0 in row for row in batch["attention_mask"])),
        None,
    )
    long_batch = next(
        (batch for rank in plans[0] for batch in rank
         if batch["bucket_length"] == 2048 and not batch["dummy_batch"]
         and any(0 in row for row in batch["attention_mask"])),
        None,
    )
    if multi is None or long_batch is None:
        raise RuntimeError("Fixture lacks required multirow or padded2048 native controls.")
    model = load_text_model(args.model, revision=MODEL_REVISION, dtype=torch.bfloat16).to("cuda").eval()
    model.requires_grad_(False)
    methods_checked = native_method_check(model)
    index = json.loads((Path(args.model) / "model.safetensors.index.json").read_text())
    weight_checks = []
    for name in ("model.embed_tokens.weight", "model.layers.0.linear_attn.in_proj_qkv.weight",
                 "model.layers.63.mlp.down_proj.weight", "lm_head.weight"):
        source_name = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
        with safe_open(Path(args.model) / index["weight_map"][source_name], framework="pt") as stream:
            expected = stream.get_tensor(source_name).reshape(-1)[:32]
            actual = model.get_parameter(name).detach().reshape(-1)[:32].cpu()
            equal = torch.equal(actual, expected.to(actual.dtype))
        if not equal:
            raise RuntimeError("Official checkpoint sample mismatch: " + name)
        weight_checks.append({"parameter": name, "sampled_elements": 32, "exact": equal})
    print("native_model_loaded_and_verified", flush=True)
    parameter_versions = {name: p._version for name, p in model.named_parameters()}

    inputs = native_tensors(multi, device="cuda")
    if set(inputs) != {"input_ids", "attention_mask", "position_ids"} or inputs["attention_mask"].ndim != 2:
        raise RuntimeError("Non-native model arguments were introduced.")
    valid = inputs["attention_mask"].bool()
    with torch.inference_mode():
        baseline = model(**inputs, use_cache=False).logits
        if not bool(torch.isfinite(baseline[valid]).all()):
            raise RuntimeError("Nonfinite native multirow logits.")
        changed_ids = inputs["input_ids"].clone()
        first_length = int(valid[0].sum())
        changed_ids[0, :first_length] = changed_ids[0, :first_length].roll(1)
        changed = model(**{**inputs, "input_ids": changed_ids}, use_cache=False).logits
        other_rows = valid.clone()
        other_rows[0] = False
        row_error = float((baseline[other_rows] - changed[other_rows]).abs().max())
        del changed
        changed_ids = inputs["input_ids"].clone()
        changed_ids[~valid] = (tokenizer.eos_token_id + 1) % model.config.vocab_size
        changed = model(**{**inputs, "input_ids": changed_ids}, use_cache=False).logits
        padding_error = float((baseline[valid] - changed[valid]).abs().max())
        del baseline, changed, changed_ids
        long_inputs = native_tensors(long_batch, device="cuda")
        long_output = model(**long_inputs, use_cache=False).logits
        long_finite = bool(torch.isfinite(long_output[long_inputs["attention_mask"].bool()]).all())
        del long_output
    if row_error != 0 or padding_error != 0 or not long_finite:
        raise RuntimeError("Native row/padding isolation or full2048 forward failed.")
    print("native_forward_and_perturbation_controls_passed", flush=True)

    captured = []
    def activate_gradient(_module, _args, output):
        output.requires_grad_(True)
        output.retain_grad()
        captured.append(output)
    hook = model.model.embed_tokens.register_forward_hook(activate_gradient)
    with torch.enable_grad():
        output = model(**inputs, use_cache=False).logits
        target_row = 1
        loss = output[target_row, valid[target_row]].float().square().mean()
        loss.backward()
    hook.remove()
    inactive = torch.ones_like(valid)
    inactive[target_row] = ~valid[target_row]
    if len(captured) != 1 or captured[0].grad is None:
        raise RuntimeError("Expected native embedding-activation gradients.")
    gradient_error = float(captured[0].grad[inactive].abs().max())
    frozen = all(
        p.grad is None and not p.requires_grad and p._version == parameter_versions[name]
        for name, p in model.named_parameters()
    )
    if gradient_error != 0 or not frozen:
        raise RuntimeError("Native activation-gradient isolation failed.")
    native_method_check(model)
    folder = Path(__file__).parent
    result = {
        "schema": 1, "gate": "qwen_native_document_batching_v1",
        "status": "passed_native_document_batching_v1",
        "model": MODEL_ID, "revision": MODEL_REVISION,
        "planner_sha256": sha(folder / "qwen_native_batching.py"),
        "loader_sha256": sha(folder / "qwen_packing.py"),
        "trainer_sha256": sha(folder / "qwen_train_native.py"),
        "gate_sha256": sha(__file__),
        "objective_helper_sha256": sha(folder / "retention.py"),
        "fixture_sha256": sha(args.fixture),
        "prepared_manifest_sha256": fixture["prepared_manifest_sha256"],
        "reference_manifest_sha256": fixture["reference_manifest_sha256"],
        "numerical_policy": dict(NUMERICAL_POLICY),
        "qualified_planner_configs": CONFIGS,
        "coverage_checks": coverage, "objective_weighting_checks": weighting,
        "native_methods_checked": methods_checked,
        "native_modeling_source_sha256": sha(inspect.getsourcefile(type(model))),
        "loaded_weight_samples": weight_checks,
        "row_perturbation_max_absolute": row_error,
        "masked_padding_perturbation_max_absolute": padding_error,
        "inactive_embedding_gradient_max_absolute": gradient_error,
        "frozen_parameters_unchanged": frozen,
        "multirow_dimensions": list(inputs["input_ids"].shape),
        "multirow_source_provenance": multi["provenance"],
        "actual2048_dimensions": list(long_inputs["input_ids"].shape),
        "actual2048_source_provenance": long_batch["provenance"],
        "actual2048_valid_logits_finite": long_finite,
        "rendering": rendering,
        "prior_packed_gate": {
            "sha256": sha(args.prior_packed_gate), "status": prior["status"],
            "original_failed_attempt": prior["original_failed_attempt"],
        },
        "torch": torch.__version__, "transformers": transformers.__version__,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
