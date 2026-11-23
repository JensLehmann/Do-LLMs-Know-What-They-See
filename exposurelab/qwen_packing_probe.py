"""GPU correctness gate for Qwen packed-document convolution and recurrence.

No pretrained weights are required by the default tiny-model test. It compares
native separate-document logits/gradients with split and fused packed forwards,
including checkpoint recomputation, variable lengths, padding and a leakage test.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from .packing import make_attention_mask
from .qwen_packing import install_document_isolation, document_layout


def summarize_difference(actual, expected):
    import torch
    difference = actual.float() - expected.float()
    return {
        "max_absolute": float(difference.abs().max()),
        "relative_l2": float(
            torch.linalg.vector_norm(difference)
            / torch.linalg.vector_norm(expected.float()).clamp_min(1e-12)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026110301)
    parser.add_argument("--max-logit-error", type=float, default=0.02)
    parser.add_argument("--max-logit-relative-error", type=float, default=0.01)
    parser.add_argument("--max-gradient-relative-error", type=float, default=0.03)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a new correctness-probe output path.")

    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    if not torch.cuda.is_available():
        raise SystemExit("This fused-kernel probe requires an assigned CUDA device.")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    device = torch.device("cuda")
    config = Qwen3_5TextConfig(
        vocab_size=257, hidden_size=256, intermediate_size=512,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_num_key_heads=2, linear_num_value_heads=6,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_conv_kernel_dim=4, max_position_embeddings=1024,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False,
        attention_dropout=0.0, dtype="bfloat16",
        rope_parameters={
            "rope_type": "default", "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [6, 5, 5], "mrope_interleaved": True,
        },
    )
    config._attn_implementation = "sdpa"
    native = Qwen3_5ForCausalLM(config).to(device=device, dtype=torch.float32)
    split = copy.deepcopy(native)
    fused = copy.deepcopy(native)
    for model, mode in ((split, "split"), (fused, "fused")):
        install_document_isolation(model, mode=mode)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for model in (native, split, fused):
        model.train()

    lengths = ((7, 65, 129), (11, 33, 70))
    sequence_length = 257
    ids = torch.zeros((2, sequence_length), dtype=torch.long, device=device)
    docs = torch.full_like(ids, -1)
    positions = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for row, sizes in enumerate(lengths):
        cursor = 0
        for document, length in enumerate(sizes):
            tokens = torch.randint(3, config.vocab_size, (length,), device=device)
            ids[row, cursor:cursor + length] = tokens
            docs[row, cursor:cursor + length] = document
            positions[row, cursor:cursor + length] = torch.arange(length, device=device)
            labels[row, cursor + 1:cursor + length] = tokens[1:]
            cursor += length
    layout = document_layout(docs)
    mask = make_attention_mask(docs, torch.bfloat16)
    valid_count = int((labels != -100).sum())
    started = time.monotonic()

    def forward_and_backward(model, packed):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if packed:
                output = model(
                    input_ids=ids, position_ids=positions, attention_mask=mask,
                    document_ids=docs, use_cache=False,
                ).logits
                logits = output.reshape(-1, config.vocab_size).index_select(0, layout.indices)
                loss = F.cross_entropy(
                    output[:, :-1].reshape(-1, config.vocab_size).float(),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100, reduction="sum",
                ) / valid_count
            else:
                outputs, losses = [], []
                for row, start, end in layout.spans:
                    output = model(
                        input_ids=ids[row:row + 1, start:end],
                        use_cache=False,
                    ).logits
                    outputs.append(output.squeeze(0))
                    losses.append(F.cross_entropy(
                        output[:, :-1].reshape(-1, config.vocab_size).float(),
                        labels[row:row + 1, start + 1:end].reshape(-1),
                        reduction="sum",
                    ))
                logits = torch.cat(outputs, dim=0)
                loss = sum(losses) / valid_count
        loss.backward()
        gradients = {
            name: p.grad.detach().float().cpu()
            for name, p in model.named_parameters() if p.grad is not None
        }
        return logits.detach().float().cpu(), float(loss), gradients

    expected, expected_loss, expected_grad = forward_and_backward(native, False)
    checks = {}
    for name, model in (("split", split), ("fused", fused)):
        actual, loss, gradients = forward_and_backward(model, True)
        if gradients.keys() != expected_grad.keys():
            raise RuntimeError(f"{name}: parameter-gradient coverage differs.")
        actual_gradient = torch.cat([gradients[n].flatten() for n in sorted(gradients)])
        target_gradient = torch.cat([expected_grad[n].flatten() for n in sorted(expected_grad)])
        checks[name] = {
            "logits": summarize_difference(actual, expected),
            "gradient": summarize_difference(actual_gradient, target_gradient),
            "loss": loss, "native_loss": expected_loss,
            "parameter_gradients": len(gradients),
        }
        if (
            checks[name]["logits"]["max_absolute"] > args.max_logit_error
            or checks[name]["logits"]["relative_l2"] > args.max_logit_relative_error
            or checks[name]["gradient"]["relative_l2"] > args.max_gradient_relative_error
        ):
            raise RuntimeError(f"{name}: numerical parity failed: {checks[name]}")

    # Changing the first document must not alter the last document's logits.
    fused.eval()
    changed = ids.clone()
    row, first_start, first_end = layout.spans[0]
    changed[row, first_start:first_end] = ids[row, first_start:first_end].roll(1)
    last_row, last_start, last_end = layout.spans[2]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        original_output = fused(
            input_ids=ids, position_ids=positions, attention_mask=mask,
            document_ids=docs, use_cache=False,
        ).logits[last_row, last_start:last_end].float()
        changed_output = fused(
            input_ids=changed, position_ids=positions, attention_mask=mask,
            document_ids=docs, use_cache=False,
        ).logits[last_row, last_start:last_end].float()
    leakage = summarize_difference(changed_output, original_output)
    if leakage["max_absolute"] > 1e-6:
        raise RuntimeError(f"Earlier-document perturbation leaked into later logits: {leakage}")

    # A loss supported only on the last document must have no activation
    # gradient on earlier documents or padded positions.
    captured = []
    def retain_embeddings(_module, _inputs, output):
        output.retain_grad()
        captured.append(output)
    hook = fused.model.embed_tokens.register_forward_hook(retain_embeddings)
    fused.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = fused(
            input_ids=ids, position_ids=positions, attention_mask=mask,
            document_ids=docs, use_cache=False,
        ).logits
        loss = logits[last_row, last_start:last_end].float().square().mean()
    loss.backward()
    hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one embedding activation for the leakage check.")
    inactive = torch.ones_like(docs, dtype=torch.bool)
    inactive[last_row, last_start:last_end] = False
    leakage_gradient = float(captured[0].grad[inactive].abs().max())
    if leakage_gradient != 0:
        raise RuntimeError(f"Cross-document/padding activation gradient is nonzero: {leakage_gradient}")

    versions = {}
    for package in ("torch", "transformers", "flash-linear-attention", "fla-core", "causal-conv1d", "triton"):
        versions[package] = importlib.metadata.version(package)
    report = {
        "status": "passed_tiny_model_forward_gradient_and_isolation",
        "numerical_policy": {
            "allow_tf32": False,
            "allow_bf16_reduced_precision_reduction": True,
            "attention_implementation": "sdpa",
            "sdpa_backend_policy": "automatic",
        },
        "versions": versions, "gpu": torch.cuda.get_device_name(),
        "config": config.to_dict(), "seed": args.seed,
        "document_lengths": lengths, "padded_sequence_length": sequence_length,
        "valid_loss_tokens": valid_count, "checks": checks,
        "cross_document_logit_error": leakage,
        "cross_document_and_padding_activation_gradient": leakage_gradient,
        "thresholds": {
            "max_logit_absolute": args.max_logit_error,
            "max_logit_relative_l2": args.max_logit_relative_error,
            "max_gradient_relative_l2": args.max_gradient_relative_error,
            "cross_document_logit_absolute": 1e-6,
            "cross_document_activation_gradient": 0,
        },
        "gradient_checkpointing_tested": True,
        "elapsed_seconds": time.monotonic() - started,
        "adapter_sha256": hashlib.sha256(Path(__file__).with_name("qwen_packing.py").read_bytes()).hexdigest(),
        "scope": "Tiny architecture correctness only; full-checkpoint loading and performance still require validation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"status": report["status"], "checks": checks, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
