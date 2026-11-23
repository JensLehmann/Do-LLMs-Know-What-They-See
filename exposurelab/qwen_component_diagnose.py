"""Compare isolated Qwen components on identical full-checkpoint activations."""

from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
from pathlib import Path
import time

from .packing import make_attention_mask
from .qwen_packing import (
    _fused_delta, _split_delta, document_layout, install_document_isolation,
    load_text_model,
)
from .qwen_packing_probe import summarize_difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a fresh component diagnostic.")
    import torch
    import torch.nn.functional as F

    faulthandler.dump_traceback_later(120, repeat=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    started = time.monotonic()
    fixture = json.loads(args.fixture.read_text())
    row = fixture["pack"]
    ids = torch.tensor([row["input_ids"]], device="cuda")
    docs = torch.tensor([row["document_ids"]], device="cuda")
    positions = torch.tensor([row["position_ids"]], device="cuda")
    layout = document_layout(docs)
    model = load_text_model(args.model, dtype=torch.bfloat16).to("cuda").eval()
    model.requires_grad_(False)
    install_document_isolation(model)
    activations = {}
    selected = (0, 32, 62)
    handles = []
    for index in selected:
        def capture(_module, _inputs, output, index=index):
            activations[index] = output.detach()
        handles.append(model.model.layers[index].input_layernorm.register_forward_hook(capture))
    with torch.inference_mode():
        model(
            input_ids=ids, document_ids=docs, position_ids=positions,
            attention_mask=make_attention_mask(docs, torch.bfloat16),
            use_cache=False, logits_to_keep=1,
        )
    for handle in handles:
        handle.remove()
    print("activations_captured", flush=True)

    def valid(tensor):
        return tensor.reshape(-1, *tensor.shape[2:]).index_select(0, layout.indices)

    def concatenate_pieces(fn, tensor):
        return torch.cat([
            fn(tensor[r:r+1, start:end]).squeeze(0)
            for r, start, end in layout.spans
        ], dim=0)

    def metrics(actual, expected):
        summary = summarize_difference(actual, expected)
        parts = []
        offset = 0
        for _, start, end in layout.spans:
            n = end - start
            parts.append(summarize_difference(actual[offset:offset+n], expected[offset:offset+n]))
            offset += n
        return {**summary, "per_document": parts}

    results = {}
    with torch.inference_mode():
        for index in selected:
            mixer = model.model.layers[index].linear_attn
            hidden = activations[index]
            stages = {}
            projections = {}
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                projection = getattr(mixer, name)
                whole = projection(hidden)
                separate = concatenate_pieces(projection, hidden)
                projections[name] = whole
                stages[name + "_whole_vs_documentwise"] = metrics(valid(whole), separate)
            projected = projections["in_proj_qkv"]

            def convolve(tensor, seq_idx=None):
                return mixer.causal_conv1d_fn(
                    x=tensor.transpose(1, 2), weight=mixer.conv1d.weight.squeeze(1),
                    bias=mixer.conv1d.bias, activation=mixer.activation, seq_idx=seq_idx,
                ).transpose(1, 2)

            whole_conv = convolve(projected, layout.seq_idx)
            separate_conv = concatenate_pieces(convolve, projected)
            stages["convolution_identical_inputs"] = metrics(valid(whole_conv), separate_conv)
            batch, length, _ = whole_conv.shape
            q, k, v = torch.split(
                whole_conv, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1
            )
            q = q.reshape(batch, length, -1, mixer.head_k_dim)
            k = k.reshape(batch, length, -1, mixer.head_k_dim)
            v = v.reshape(batch, length, -1, mixer.head_v_dim)
            repeat = mixer.num_v_heads // mixer.num_k_heads
            q = q.repeat_interleave(repeat, dim=2)
            k = k.repeat_interleave(repeat, dim=2)
            beta = projections["in_proj_b"].sigmoid()
            gate = -mixer.A_log.float().exp() * F.softplus(
                projections["in_proj_a"].float() + mixer.dt_bias
            )
            common = [valid(x).unsqueeze(0).contiguous() for x in (q, k, v, gate, beta)]
            recurrent, _ = mixer.chunk_gated_delta_rule(
                common[0], common[1], common[2], g=common[3], beta=common[4],
                initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=layout.cu_seqlens, cu_seqlens_cpu=layout.cu_seqlens_cpu,
            )
            pieces = []
            offset = 0
            for _, start, end in layout.spans:
                n = end - start
                inputs = [x[:, offset:offset+n].contiguous() for x in common]
                output, _ = mixer.chunk_gated_delta_rule(
                    inputs[0], inputs[1], inputs[2], g=inputs[3], beta=inputs[4],
                    initial_state=None, output_final_state=False,
                    use_qk_l2norm_in_kernel=True,
                )
                pieces.append(output.squeeze(0))
                offset += n
            recurrent = recurrent.squeeze(0)
            stages["recurrence_identical_inputs"] = metrics(recurrent, torch.cat(pieces, dim=0))
            z = valid(projections["in_proj_z"]).reshape(-1, mixer.num_v_heads, mixer.head_v_dim)

            def normalize(output, gate_z):
                return mixer.norm(
                    output.reshape(-1, mixer.head_v_dim),
                    gate_z.reshape(-1, mixer.head_v_dim),
                ).reshape(-1, mixer.value_dim)

            normalized = normalize(recurrent, z)
            pieces, offset = [], 0
            for _, start, end in layout.spans:
                n = end - start
                pieces.append(normalize(recurrent[offset:offset+n], z[offset:offset+n]))
                offset += n
            stages["gated_norm_identical_inputs"] = metrics(normalized, torch.cat(pieces, dim=0))
            out = mixer.out_proj(normalized)
            pieces, offset = [], 0
            for _, start, end in layout.spans:
                n = end - start
                pieces.append(mixer.out_proj(normalized[offset:offset+n]))
                offset += n
            stages["output_projection_identical_inputs"] = metrics(out, torch.cat(pieces, dim=0))
            stages["complete_mixer_identical_hidden_input"] = metrics(
                valid(_fused_delta(mixer, hidden, layout)),
                valid(_split_delta(mixer, hidden, layout)),
            )
            results[str(index)] = stages
            print("layer_complete", index, json.dumps({
                name: {k: v for k, v in value.items() if k != "per_document"}
                for name, value in stages.items()
            }), flush=True)
    result = {
        "status": "component_diagnostic_only_no_gate_override",
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(Path(__file__).with_name("qwen_packing.py").read_bytes()).hexdigest(),
        "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "selected_layers": selected, "components": results,
        "document_lengths": fixture["document_lengths"],
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    faulthandler.cancel_dump_traceback_later()
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
