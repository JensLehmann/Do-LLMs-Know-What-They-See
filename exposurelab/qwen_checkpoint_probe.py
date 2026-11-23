"""Validate the real Qwen text checkpoint and non-thinking packed forward."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from .packing import make_attention_mask
from .qwen_chat import MODEL_ID, MODEL_REVISION, render_nonthinking, rendering_receipt
from .qwen_packing import install_document_isolation, load_text_model, document_layout
from .qwen_packing_probe import summarize_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-logit-error", type=float, default=0.125)
    parser.add_argument("--max-logit-relative-error", type=float, default=0.005)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh full-checkpoint probe output.")
    import torch
    import transformers
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("An assigned CUDA device is required.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False
    )
    receipt = rendering_receipt(tokenizer)
    messages = [
        {"role": "user", "content": "Name the color assigned to entry Kestrel."},
        {"role": "assistant", "content": "Amber."},
    ]
    texts = [
        "Entry Linden is paired with the catalog color Indigo.",
        render_nonthinking(tokenizer, messages),
        "The archive records a circular emblem beside item Harrier.",
    ]
    sequences = [
        tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
        for text in texts
    ]
    started = time.monotonic()
    model = load_text_model(
        args.model, revision=args.revision, dtype=torch.bfloat16,
    ).to("cuda").eval()
    model.requires_grad_(False)
    native_logits = []
    with torch.inference_mode():
        for tokens in sequences:
            native_logits.append(model(
                input_ids=torch.tensor([tokens], device="cuda"), use_cache=False,
            ).logits[0].float().cpu())
    expected = torch.cat(native_logits, dim=0)
    length = sum(map(len, sequences)) + 13
    ids = torch.full((1, length), tokenizer.pad_token_id, device="cuda", dtype=torch.long)
    docs = torch.full_like(ids, -1)
    positions = torch.zeros_like(ids)
    cursor = 0
    for doc, tokens in enumerate(sequences):
        n = len(tokens)
        ids[0, cursor:cursor + n] = torch.tensor(tokens, device="cuda")
        docs[0, cursor:cursor + n] = doc
        positions[0, cursor:cursor + n] = torch.arange(n, device="cuda")
        cursor += n
    layout = document_layout(docs)
    install_document_isolation(model, mode="fused")
    with torch.inference_mode():
        packed_logits = model(
            input_ids=ids, document_ids=docs, position_ids=positions,
            attention_mask=make_attention_mask(docs, torch.bfloat16), use_cache=False,
        ).logits[0, :cursor].float().cpu()
    difference = summarize_difference(packed_logits, expected)
    if (
        difference["max_absolute"] > args.max_logit_error
        or difference["relative_l2"] > args.max_logit_relative_error
    ):
        raise RuntimeError(f"Full-checkpoint packed/separate logit mismatch: {difference}")
    # The adapter must not alter the normal no-document_ids inference path.
    with torch.inference_mode():
        passthrough = model(
            input_ids=torch.tensor([sequences[1]], device="cuda"), use_cache=False,
        ).logits[0].float().cpu()
    native_difference = summarize_difference(passthrough, native_logits[1])
    if native_difference["max_absolute"] != 0:
        raise RuntimeError(f"Adapter changed ordinary inference: {native_difference}")
    result = {
        "status": "passed_text_loading_nonthinking_and_full_checkpoint_packing",
        "model": MODEL_ID, "revision": args.revision,
        "local_model_argument": args.model,
        "transformers": transformers.__version__, "torch": torch.__version__,
        "language_model_parameters": sum(p.numel() for p in model.parameters()),
        "document_lengths": list(map(len, sequences)),
        "packed_nonpadding_tokens": cursor, "padding_tokens": length - cursor,
        "logit_difference": difference, "native_passthrough_difference": native_difference,
        "thresholds": {
            "max_absolute_logit_error": args.max_logit_error,
            "max_relative_l2_logit_error": args.max_logit_relative_error,
            "native_passthrough_max_absolute": 0,
        },
        "rendering": receipt,
        "adapter_sha256": hashlib.sha256(Path(__file__).with_name("qwen_packing.py").read_bytes()).hexdigest(),
        "elapsed_seconds": time.monotonic() - started,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "Full checkpoint forward/loading/rendering; parameter-gradient parity uses the separate tiny-model gate.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "status": result["status"], "difference": difference,
        "parameters": result["language_model_parameters"], "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
