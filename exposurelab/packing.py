"""Pack complete passages with explicit document isolation metadata."""

from __future__ import annotations

from collections.abc import Iterable, Iterator


def pack_documents(documents: Iterable[dict], block_size: int, pad_id: int) -> Iterator[dict]:
    """Input document tokens already include EOS. No experimental truncation."""
    if block_size < 2:
        raise ValueError("Block size must be at least two.")
    ids, doc_ids, positions, labels, records = [], [], [], [], []
    document = 0

    def finish():
        n = len(ids)
        return {
            "input_ids": ids + [pad_id] * (block_size - n),
            "document_ids": doc_ids + [-1] * (block_size - n),
            "position_ids": positions + [0] * (block_size - n),
            "labels": labels + [-100] * (block_size - n),
            "records": records,
            "nonpadding_tokens": n,
        }

    for row in documents:
        tokens = row["token_ids"]
        if len(tokens) < 2 or len(tokens) > block_size:
            raise ValueError("Each document must fit intact and have at least two tokens.")
        if len(ids) + len(tokens) > block_size:
            yield finish()
            ids, doc_ids, positions, labels, records = [], [], [], [], []
            document = 0
        ids.extend(tokens)
        doc_ids.extend([document] * len(tokens))
        positions.extend(range(len(tokens)))
        # Do not train prediction of the next document's first token from the previous one.
        labels.extend([-100, *tokens[1:]])
        if row.get("record") is not None:
            records.append(row["record"])
        document += 1
    if ids:
        yield finish()


def attention_allowed(document_ids: list[int]) -> list[list[bool]]:
    """Reference mask for unit tests; runtime uses a vectorized torch implementation."""
    return [
        [((row >= col and doc >= 0 and doc == document_ids[col]) or
          (doc < 0 and row == col)) for col in range(len(document_ids))]
        for row, doc in enumerate(document_ids)
    ]


def make_attention_mask(document_ids, dtype):
    import torch
    length = document_ids.shape[-1]
    causal = torch.arange(length, device=document_ids.device)
    allowed = (
        (document_ids[:, :, None] == document_ids[:, None, :]) &
        (document_ids[:, :, None] >= 0) &
        (causal[:, None] >= causal[None, :])
    )
    # A harmless self-edge for padded queries prevents entirely masked softmax rows.
    allowed |= ((document_ids[:, :, None] < 0) &
                torch.eye(length, device=document_ids.device, dtype=torch.bool)[None])
    return torch.where(allowed[:, None], 0.0, torch.finfo(dtype).min).to(dtype)
