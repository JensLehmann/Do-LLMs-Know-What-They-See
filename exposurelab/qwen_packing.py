"""Document-isolated training for the Qwen3.8 release's Qwen3.5 architecture.

The pinned Transformers 5.8.0 model isolates full-attention tokens with a 4-D
mask, but its DeltaNet path does not pass document boundaries to convolution
or recurrence. This adapter supplies BOTH boundaries. Its ``split`` path is
an independently executed per-document reference; ``fused`` uses seq_idx and
cu_seqlens. Normal inference without document_ids uses the native forward.

The projection/norm ordering follows Apache-2.0 Transformers' Qwen3.5 model
implementation (copyright 2025 The Qwen Team and HuggingFace Inc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType


@dataclass
class DocumentLayout:
    indices: object
    cu_seqlens: object
    cu_seqlens_cpu: object
    spans: tuple[tuple[int, int, int], ...]
    seq_idx: object
    batch_size: int
    sequence_length: int


def document_layout(document_ids):
    """Validate right-padded contiguous documents and make kernel boundaries."""
    import torch

    if document_ids.ndim != 2:
        raise ValueError("document_ids must have shape [batch, sequence].")
    batch, length = document_ids.shape
    if batch < 1 or length < 1:
        raise ValueError("Empty packed tensor.")
    rows = document_ids.detach().cpu().tolist()
    spans, lengths, indices = [], [], []
    for row_index, row in enumerate(rows):
        seen = set()
        start = 0
        padded = False
        while start < length:
            doc = row[start]
            if doc < 0:
                if any(value != -1 for value in row[start:]):
                    raise ValueError("Only a right-padding suffix of -1 is allowed.")
                padded = True
                break
            if doc in seen:
                raise ValueError("A document identifier must occupy one contiguous span.")
            seen.add(doc)
            end = start + 1
            while end < length and row[end] == doc:
                end += 1
            spans.append((row_index, start, end))
            lengths.append(end - start)
            indices.extend(range(row_index * length + start, row_index * length + end))
            start = end
        if not seen and not padded:
            raise ValueError("Malformed empty document row.")
    # Alignment may supply a wholly masked pack. Give kernels one isolated
    # dummy token: it has no supervised target or reference-loss contribution.
    if not spans:
        spans = [(0, 0, 1)]
        lengths = [1]
        indices = [0]
    boundaries = [0]
    for n in lengths:
        boundaries.append(boundaries[-1] + n)
    cu_cpu = torch.tensor(boundaries, dtype=torch.long)
    return DocumentLayout(
        indices=torch.tensor(indices, dtype=torch.long, device=document_ids.device),
        cu_seqlens=cu_cpu.to(document_ids.device),
        cu_seqlens_cpu=cu_cpu,
        spans=tuple(spans),
        seq_idx=document_ids.to(dtype=torch.int32).contiguous(),
        batch_size=batch,
        sequence_length=length,
    )


def _split_delta(self, hidden_states, layout):
    """Reference path: the unmodified mixer sees one document at a time."""
    import torch

    batch, length, width = hidden_states.shape
    pieces = []
    for row, start, end in layout.spans:
        piece = self._isolation_native_forward(
            hidden_states[row:row + 1, start:end],
            cache_params=None, attention_mask=None,
        )
        pieces.append(piece.squeeze(0))
    values = torch.cat(pieces, dim=0)
    flat = values.new_zeros((batch * length, width))
    return flat.index_copy(0, layout.indices, values).view(batch, length, width)


def _fused_delta(self, hidden_states, layout):
    """Same mixer with convolution and recurrent state reset per document."""
    import torch
    import torch.nn.functional as F

    if self.causal_conv1d_fn is None:
        raise RuntimeError("Fused document isolation requires causal-conv1d.")
    if not self.chunk_gated_delta_rule.__module__.startswith("fla."):
        raise RuntimeError("Fused document isolation requires the FLA chunk kernel.")
    batch, length, _ = hidden_states.shape
    projected = self.in_proj_qkv(hidden_states).transpose(1, 2)
    projected = self.causal_conv1d_fn(
        x=projected,
        weight=self.conv1d.weight.squeeze(1),
        bias=self.conv1d.bias,
        activation=self.activation,
        seq_idx=layout.seq_idx,
    ).transpose(1, 2)
    query, key, value = torch.split(
        projected, [self.key_dim, self.key_dim, self.value_dim], dim=-1
    )
    query = query.reshape(batch, length, -1, self.head_k_dim)
    key = key.reshape(batch, length, -1, self.head_k_dim)
    value = value.reshape(batch, length, -1, self.head_v_dim)
    z = self.in_proj_z(hidden_states).reshape(batch, length, -1, self.head_v_dim)
    beta = self.in_proj_b(hidden_states).sigmoid()
    a = self.in_proj_a(hidden_states)
    gate = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        repeats = self.num_v_heads // self.num_k_heads
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)

    def flatten_valid(tensor):
        return tensor.reshape(batch * length, *tensor.shape[2:]).index_select(
            0, layout.indices
        ).unsqueeze(0).contiguous()

    mixed, _ = self.chunk_gated_delta_rule(
        flatten_valid(query),
        flatten_valid(key),
        flatten_valid(value),
        g=flatten_valid(gate),
        beta=flatten_valid(beta),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=layout.cu_seqlens,
        cu_seqlens_cpu=layout.cu_seqlens_cpu,
    )
    valid_z = flatten_valid(z)
    mixed = self.norm(
        mixed.reshape(-1, self.head_v_dim),
        valid_z.reshape(-1, self.head_v_dim),
    ).reshape(-1, self.value_dim)
    values = self.out_proj(mixed)
    flat = values.new_zeros((batch * length, self.hidden_size))
    return flat.index_copy(0, layout.indices, values).view(batch, length, self.hidden_size)


def _decoder_forward(
    self, hidden_states, position_embeddings, attention_mask=None,
    position_ids=None, past_key_values=None, document_ids=None,
    document_layout_metadata=None, **kwargs,
):
    if document_ids is None:
        return self._isolation_native_forward(
            hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, **kwargs,
        )
    if past_key_values is not None or kwargs.get("use_cache", False):
        raise ValueError("Packed document training must not use a generation cache.")
    if self.layer_type != "linear_attention":
        return self._isolation_native_forward(
            hidden_states, position_embeddings=position_embeddings,
            attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=None, **kwargs,
        )
    layout = document_layout_metadata or document_layout(document_ids)
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    mixer = _fused_delta if self._isolation_mode == "fused" else _split_delta
    hidden_states = mixer(self.linear_attn, hidden_states, layout)
    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    return residual + self.mlp(hidden_states)


def _linear_mask(self, attention_mask, past_key_values):
    if attention_mask is not None and attention_mask.ndim == 4:
        # The decoder receives explicit document_ids for its DeltaNet mixer;
        # the original 4-D additive mask is still used by full attention.
        return None
    return self._isolation_native_linear_mask(attention_mask, past_key_values)


def _text_forward(
    self, input_ids=None, attention_mask=None, position_ids=None,
    past_key_values=None, inputs_embeds=None, use_cache=None,
    document_ids=None, **kwargs,
):
    if document_ids is not None:
        if past_key_values is not None or use_cache:
            raise ValueError("Packed document forward requires use_cache=False.")
        if attention_mask is None or attention_mask.ndim != 4:
            raise ValueError("Packed full attention requires the explicit 4-D document mask.")
        if position_ids is None or position_ids.shape != document_ids.shape:
            raise ValueError("Packed forward needs reset 2-D position_ids for every document.")
        if input_ids is None or input_ids.shape != document_ids.shape:
            raise ValueError("Packed document_ids must match input_ids.")
        layout = document_layout(document_ids)
        actual_positions = position_ids.reshape(-1).index_select(0, layout.indices)
        expected_positions = position_ids.new_tensor(
            [i for _, start, end in layout.spans for i in range(end - start)]
        )
        if not bool((actual_positions == expected_positions).all()):
            raise ValueError("Position IDs must start at zero in every document.")
        kwargs["document_ids"] = document_ids
        kwargs["document_layout_metadata"] = layout
    elif attention_mask is not None and attention_mask.ndim == 4:
        raise ValueError("A 4-D mask is unsafe for DeltaNet without explicit document_ids.")
    return self._isolation_native_forward(
        input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
        past_key_values=past_key_values, inputs_embeds=inputs_embeds,
        use_cache=use_cache, **kwargs,
    )


def install_document_isolation(model, *, mode="fused"):
    """Patch only module methods; checkpoint parameter names remain unchanged."""
    import transformers

    if transformers.__version__ != "5.8.0":
        raise RuntimeError("This adapter is pinned and source-reviewed for Transformers 5.8.0.")
    if mode not in ("fused", "split"):
        raise ValueError("Select fused kernels or the split-document reference.")
    if model.config.model_type != "qwen3_5_text":
        raise ValueError("Load the text-only Qwen3_5ForCausalLM checkpoint.")
    text = model.model
    if hasattr(text, "_isolation_native_forward"):
        raise ValueError("Do not install document isolation twice.")
    for layer in text.layers:
        if type(layer).__name__ != "Qwen3_5DecoderLayer":
            raise ValueError("Unexpected decoder class.")
        layer._isolation_mode = mode
        layer._isolation_native_forward = layer.forward
        layer.forward = MethodType(_decoder_forward, layer)
        if layer.layer_type == "linear_attention":
            layer.linear_attn._isolation_native_forward = layer.linear_attn.forward
            if mode == "fused" and (
                layer.linear_attn.causal_conv1d_fn is None
                or not layer.linear_attn.chunk_gated_delta_rule.__module__.startswith("fla.")
            ):
                raise RuntimeError("Fused training requires causal-conv1d and FLA kernels.")
    text._isolation_native_forward = text.forward
    text._isolation_native_linear_mask = text._update_linear_attn_mask
    text._update_linear_attn_mask = MethodType(_linear_mask, text)
    text.forward = MethodType(_text_forward, text)
    model._document_isolation_mode = mode
    return model


def load_text_model(model_path, *, revision=None, dtype=None, **kwargs):
    """Use the native text-prefix conversion; refuse missing language weights."""
    import torch
    import transformers
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    if transformers.__version__ != "5.8.0":
        raise RuntimeError("Use the reviewed Transformers 5.8.0 environment.")
    config = Qwen3_5TextConfig.from_pretrained(model_path, revision=revision)
    config.use_cache = False
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_path, revision=revision, config=config,
        dtype=dtype or torch.float32, attn_implementation="sdpa",
        trust_remote_code=False, output_loading_info=True, **kwargs,
    )
    for name in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(name):
            raise RuntimeError(f"Text checkpoint has {name}: {info[name]}")
    unexpected = [
        key for key in info.get("unexpected_keys", [])
        if not (key.startswith("mtp.") or key.startswith("model.visual."))
    ]
    if unexpected:
        raise RuntimeError(f"Unexpected non-vision/MTP parameters: {unexpected}")
    model.config.use_cache = False
    return model
