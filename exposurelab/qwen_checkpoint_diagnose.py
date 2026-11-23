"""Localize full-weight packing differences without changing acceptance gates."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import time

from .packing import make_attention_mask
from .qwen_chat import MODEL_REVISION, render_nonthinking, rendering_receipt
from .qwen_packing import document_layout, install_document_isolation, load_text_model
from .qwen_packing_probe import summarize_difference


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--disable-bf16-reduced-precision", action="store_true")
    parser.add_argument("--activation-gradient-checks", action="store_true")
    parser.add_argument("--block-probe-json", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit("Use a fresh diagnostic output.")
    import faulthandler
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoTokenizer

    faulthandler.dump_traceback_later(120, repeat=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.disable_bf16_reduced_precision:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    gc.collect()
    gc.freeze()
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    receipt = rendering_receipt(tokenizer)
    texts = [
        "Entry Linden is paired with the catalog color Indigo.",
        render_nonthinking(tokenizer, [
            {"role": "user", "content": "Name the color assigned to entry Kestrel."},
            {"role": "assistant", "content": "Amber."},
        ]),
        "The archive records a circular emblem beside item Harrier.",
    ]
    sequences = [
        tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        for text in texts
    ]
    lengths = list(map(len, sequences))
    total = sum(lengths)
    padded_length = total + 13
    model = load_text_model(
        args.model, revision=MODEL_REVISION, dtype=torch.bfloat16
    ).to("cuda").eval()
    model.requires_grad_(False)
    print("model_loaded", datetime.now(timezone.utc).isoformat(), flush=True)
    # Confirm that native loading preserved actual checkpoint values. These
    # small samples also guard against accidental initialization during loading.
    from safetensors import safe_open
    index = json.loads((Path(args.model) / "model.safetensors.index.json").read_text())
    weight_checks = []
    for name in (
        "model.embed_tokens.weight", "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.63.mlp.down_proj.weight", "lm_head.weight",
    ):
        original_name = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
        with safe_open(Path(args.model) / index["weight_map"][original_name], framework="pt") as stream:
            expected_weight = stream.get_tensor(original_name).reshape(-1)[:32]
            actual_weight = model.get_parameter(name).detach().reshape(-1)[:32].cpu()
            equal = torch.equal(actual_weight, expected_weight.to(actual_weight.dtype))
        weight_checks.append({"parameter": name, "sampled_elements": 32, "exact": equal})
        if not equal:
            raise RuntimeError("Loaded language weights differ from checkpoint: " + name)
    captured = []

    def capture_layer(_module, _inputs, output):
        captured.append(output.detach().float().cpu())

    handles = [layer.register_forward_hook(capture_layer) for layer in model.model.layers]

    def run(input_ids, *, attention_mask=None, position_ids=None, document_ids=None, math=False):
        captured.clear()
        backend = sdpa_kernel(SDPBackend.MATH) if math else nullcontext()
        kwargs = dict(
            input_ids=input_ids, attention_mask=attention_mask,
            position_ids=position_ids, use_cache=False,
        )
        if document_ids is not None:
            kwargs["document_ids"] = document_ids
        with torch.inference_mode(), backend:
            output = model(**kwargs).logits.detach().float().cpu()
        layers = list(captured)
        if len(layers) != len(model.model.layers):
            raise RuntimeError("Unexpected decoder-hook coverage.")
        return output, layers

    def difference(actual, expected, count):
        logits, layers = actual
        target_logits, target_layers = expected
        result = {
            "logits": summarize_difference(logits[0, :count], target_logits[0, :count]),
            "layers": [
                {"layer": i, "type": model.config.layer_types[i],
                 **summarize_difference(x[0, :count], y[0, :count])}
                for i, (x, y) in enumerate(zip(layers, target_layers, strict=True))
            ],
        }
        delta = (logits[0, :count] - target_logits[0, :count]).abs()
        result["token_max_absolute"] = delta.max(dim=-1).values.tolist()
        result["argmax_mismatches"] = int((
            logits[0, :count].argmax(-1) != target_logits[0, :count].argmax(-1)
        ).sum())
        return result

    def combine(results):
        return (
            torch.cat([x[0] for x in results], dim=1),
            [torch.cat([x[1][i] for x in results], dim=1)
             for i in range(len(model.model.layers))],
        )

    def separate(*, math=False):
        return [
            run(torch.tensor([tokens], device="cuda"), math=math)
            for tokens in sequences
        ]

    native = separate()
    reference = combine(native)
    native_padded = []
    padded_outputs = []
    for i, tokens in enumerate(sequences):
        ids = torch.full((1, padded_length), tokenizer.pad_token_id, device="cuda", dtype=torch.long)
        ids[0, :len(tokens)] = torch.tensor(tokens, device="cuda")
        mask = torch.zeros_like(ids)
        mask[0, :len(tokens)] = 1
        positions = torch.zeros_like(ids)
        positions[0, :len(tokens)] = torch.arange(len(tokens), device="cuda")
        padded = run(ids, attention_mask=mask, position_ids=positions)
        native_padded.append(difference(padded, native[i], len(tokens)))
        padded_outputs.append((
            padded[0][:, :len(tokens)],
            [x[:, :len(tokens)] for x in padded[1]],
        ))
    print("native_shape_controls_complete", flush=True)

    ids = torch.full((1, padded_length), tokenizer.pad_token_id, device="cuda", dtype=torch.long)
    docs = torch.full_like(ids, -1)
    positions = torch.zeros_like(ids)
    cursor = 0
    for index, tokens in enumerate(sequences):
        n = len(tokens)
        ids[0, cursor:cursor+n] = torch.tensor(tokens, device="cuda")
        docs[0, cursor:cursor+n] = index
        positions[0, cursor:cursor+n] = torch.arange(n, device="cuda")
        cursor += n
    layout = document_layout(docs)
    attention = make_attention_mask(docs, torch.bfloat16)
    install_document_isolation(model, mode="fused")
    fused = run(ids, attention_mask=attention, position_ids=positions, document_ids=docs)
    passthrough = run(torch.tensor([sequences[1]], device="cuda"))
    for layer in model.model.layers:
        layer._isolation_mode = "split"
    split = run(ids, attention_mask=attention, position_ids=positions, document_ids=docs)
    split_report = difference(split, reference, total)
    fused_report = difference(fused, reference, total)
    fused_vs_split = difference(fused, split, total)
    fused_vs_native_padded = difference(fused, combine(padded_outputs), total)
    print("fused_split_comparisons_complete", flush=True)

    for layer in model.model.layers:
        layer._isolation_mode = "fused"
    changed = ids.clone()
    changed[0, :lengths[0]] = ids[0, :lengths[0]].roll(1)
    perturbed = run(changed, attention_mask=attention, position_ids=positions, document_ids=docs)
    start = lengths[0] + lengths[1]
    leakage = summarize_difference(
        perturbed[0][0, start:total], fused[0][0, start:total]
    )
    per_document = []
    for row, start, end in layout.spans:
        per_document.append({
            "document": len(per_document),
            **summarize_difference(fused[0][row, start:end], reference[0][row, start:end]),
        })
    print("passthrough_and_perturbation_complete", flush=True)

    native_math = combine(separate(math=True))
    fused_math = run(
        ids, attention_mask=attention, position_ids=positions, document_ids=docs, math=True
    )
    gradient_checks = None
    if args.activation_gradient_checks:
        inputs = []

        def enable_embedding_gradient(_module, _args, output):
            output.requires_grad_(True)
            output.retain_grad()
            inputs.append(output)

        hook = model.model.embed_tokens.register_forward_hook(enable_embedding_gradient)
        gradients = {}
        start = lengths[0] + lengths[1]
        inactive = torch.ones_like(docs, dtype=torch.bool)
        inactive[0, start:total] = False
        for mode in ("fused", "split"):
            for layer in model.model.layers:
                layer._isolation_mode = mode
            model.zero_grad(set_to_none=True)
            inputs.clear()
            with torch.enable_grad():
                output = model(
                    input_ids=ids, attention_mask=attention, position_ids=positions,
                    document_ids=docs, use_cache=False,
                ).logits
                loss = output[0, start:total].float().square().mean()
                loss.backward()
            if len(inputs) != 1 or inputs[0].grad is None:
                raise RuntimeError("Expected a single embedding activation gradient.")
            gradients[mode] = inputs[0].grad.detach().float().cpu()
            if any(p.grad is not None for p in model.parameters()):
                raise RuntimeError("A frozen parameter received a gradient.")
            del output, loss
        hook.remove()
        gradient_checks = {
            "frozen_parameter_count": sum(1 for _ in model.parameters()),
            "loss_document": 2,
            "fused_outside_loss_document_max_absolute": float(gradients["fused"][inactive.cpu()].abs().max()),
            "split_outside_loss_document_max_absolute": float(gradients["split"][inactive.cpu()].abs().max()),
            "fused_vs_split": summarize_difference(gradients["fused"], gradients["split"]),
        }
        print("activation_gradient_controls_complete", json.dumps(gradient_checks), flush=True)
    block_check = None
    if args.block_probe_json:
        fixture = json.loads(args.block_probe_json.read_text())
        row = fixture["pack"]
        block_ids = torch.tensor([row["input_ids"]], device="cuda")
        block_docs = torch.tensor([row["document_ids"]], device="cuda")
        block_positions = torch.tensor([row["position_ids"]], device="cuda")
        block_layout = document_layout(block_docs)
        sizes = [end - start for _, start, end in block_layout.spans]
        valid = sum(sizes)
        if (
            block_ids.shape != (1, 2048) or len(sizes) < 2
            or len(set(sizes)) < 2 or not 0 < valid < 2048
        ):
            raise RuntimeError("Block probe must be 2048 tokens with unequal documents and right padding.")
        block_attention = make_attention_mask(block_docs, torch.bfloat16)
        for layer in model.model.layers:
            layer._isolation_mode = "fused"
        block_fused = run(
            block_ids, attention_mask=block_attention,
            position_ids=block_positions, document_ids=block_docs,
        )
        for layer in model.model.layers:
            layer._isolation_mode = "split"
        block_split = run(
            block_ids, attention_mask=block_attention,
            position_ids=block_positions, document_ids=block_docs,
        )
        block_difference = difference(block_fused, block_split, valid)
        del block_split
        for layer in model.model.layers:
            layer._isolation_mode = "fused"
        changed_block = block_ids.clone()
        changed_block[0, :sizes[0]] = block_ids[0, :sizes[0]].roll(1)
        block_changed = run(
            changed_block, attention_mask=block_attention,
            position_ids=block_positions, document_ids=block_docs,
        )
        block_check = {
            "fixture_sha256": hashlib.sha256(args.block_probe_json.read_bytes()).hexdigest(),
            "fixture_provenance": {k: v for k, v in fixture.items() if k != "pack"},
            "sequence_length": 2048, "document_lengths": sizes,
            "padding_tokens": 2048 - valid,
            "fused_vs_split": block_difference,
            "later_documents_after_first_document_perturbation": summarize_difference(
                block_changed[0][0, sizes[0]:valid],
                block_fused[0][0, sizes[0]:valid],
            ),
        }
        del block_fused, block_changed
        print("actual_block_controls_complete", json.dumps({
            "difference": block_difference["logits"],
            "perturbation": block_check["later_documents_after_first_document_perturbation"],
        }), flush=True)
    result = {
        "status": "diagnostic_only_no_gate_override",
        "model": args.model, "revision": MODEL_REVISION,
        "document_lengths": lengths, "padding_tokens": 13,
        "rendering": receipt,
        "loaded_checkpoint_weight_samples": weight_checks,
        "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "numerical_policy": {
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "attention_implementation": "sdpa",
            "sdpa_backend_policy": "automatic",
        },
        "native_independent_vs_native_right_padded": native_padded,
        "fused_vs_native_separate": fused_report,
        "split_vs_native_separate": split_report,
        "fused_vs_split_shape_matched": fused_vs_split,
        "fused_vs_native_right_padded": fused_vs_native_padded,
        "full_model_activation_gradient_checks": gradient_checks,
        "actual_training_block": block_check,
        "native_passthrough_after_adapter": difference(passthrough, native[1], lengths[1]),
        "fused_per_document": per_document,
        "last_document_after_first_document_perturbation": leakage,
        "math_sdpa_fused_vs_native_separate": difference(fused_math, native_math, total),
        "elapsed_seconds": time.monotonic() - started,
        "adapter_sha256": hashlib.sha256(Path(__file__).with_name("qwen_packing.py").read_bytes()).hexdigest(),
        "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for handle in handles:
        handle.remove()
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps({
        "status": result["status"], "output": str(args.output),
        "fused": fused_report["logits"], "split": split_report["logits"],
        "fused_vs_split": fused_vs_split["logits"],
        "native_padded": [x["logits"] for x in native_padded],
        "passthrough": result["native_passthrough_after_adapter"]["logits"],
        "perturbation": leakage,
        "math_sdpa": result["math_sdpa_fused_vs_native_separate"]["logits"],
    }, indent=2))
    return result


if __name__ == "__main__":
    main()
