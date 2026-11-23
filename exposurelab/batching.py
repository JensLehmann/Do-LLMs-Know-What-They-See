"""Group each rank's existing pack assignments without changing update size."""

from .packing import make_attention_mask


def rank_microbatches(global_batch, world_size, rank, microbatch_packs):
    if (not all(isinstance(x, int) for x in (global_batch, world_size, rank, microbatch_packs))
            or world_size < 1 or not 0 <= rank < world_size or microbatch_packs < 1
            or global_batch < world_size or global_batch % world_size
            or (global_batch // world_size) % microbatch_packs):
        raise ValueError("The per-rank pack count must divide exactly into positive microbatches.")
    offsets = list(range(rank, global_batch, world_size))
    return [offsets[start:start + microbatch_packs]
            for start in range(0, len(offsets), microbatch_packs)]


def forward_microbatch(model, packs, device, attention_dtype):
    """Return token-mean loss and supervised count for a rectangular pack batch.

    All-masked batches still run forward/backward so FSDP ranks execute the same
    collectives. Callers weight by supervised tokens across the global update.
    """
    import torch

    def tensor(key):
        return torch.tensor([pack[key] for pack in packs], dtype=torch.long, device=device)

    ids, labels, docs = tensor("input_ids"), tensor("labels"), tensor("document_ids")
    count = (labels[:, 1:] != -100).sum()
    output = model(
        input_ids=ids, labels=labels if count.item() else None,
        position_ids=tensor("position_ids"),
        attention_mask=make_attention_mask(docs, attention_dtype), use_cache=False)
    loss = output.loss if count.item() else output.logits.float().sum() * 0.0
    return loss, count
