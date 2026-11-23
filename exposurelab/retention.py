"""Reference-distribution regularization on explicitly identified replay tokens."""


def replay_target_mask(pack, spans):
    """Spans cover whole replay documents; only supervised targets are selected."""
    size = len(pack["input_ids"])
    if any(len(pack[key]) != size for key in ("labels", "document_ids", "position_ids")):
        raise ValueError("Pack field lengths differ.")
    mask = [False] * size
    previous_end = 0
    for span in spans:
        if (len(span) != 2 or any(not isinstance(x, int) or isinstance(x, bool) for x in span)
                or not previous_end <= span[0] < span[1] <= size):
            raise ValueError("Replay spans must be ordered, disjoint token intervals.")
        start, end = span
        document = pack["document_ids"][start]
        if (document < 0 or any(x != document for x in pack["document_ids"][start:end])
                or (start and pack["document_ids"][start - 1] == document)
                or (end < size and pack["document_ids"][end] == document)
                or pack["labels"][start] != -100):
            raise ValueError("A replay span must cover exactly one complete isolated document.")
        for position in range(start, end):
            mask[position] = pack["labels"][position] != -100
        previous_end = end
    return mask


def forward_kl_sum(student_logits, reference_logits, target_mask, *, chunk_size=128):
    """Sum KL(reference || student) at selected next-token targets.

    Position t's target uses logits at t-1. Computation is float32 and the
    reference is detached. Chunking bounds extra full-vocabulary temporaries;
    the caller still owns both models' logits.
    """
    import torch
    import torch.nn.functional as functional

    if (student_logits.ndim != 3 or student_logits.shape != reference_logits.shape
            or tuple(target_mask.shape) != tuple(student_logits.shape[:2])
            or target_mask.dtype != torch.bool or chunk_size < 1):
        raise ValueError("Logit shapes, Boolean target mask, or chunk size are invalid.")
    if (student_logits.device != reference_logits.device
            or target_mask.device != student_logits.device):
        raise ValueError("Logits and target mask must share a device.")
    vocabulary = student_logits.shape[-1]
    student = student_logits[:, :-1].reshape(-1, vocabulary)
    reference = reference_logits[:, :-1].detach().reshape(-1, vocabulary)
    selected = target_mask[:, 1:].reshape(-1).nonzero(as_tuple=False).flatten()
    # A connected zero preserves the student's backward graph on empty ranks.
    result = student_logits.sum(dtype=torch.float32) * 0.0
    for positions in selected.split(chunk_size):
        log_student = functional.log_softmax(student.index_select(0, positions).float(), dim=-1)
        with torch.no_grad():
            log_reference = functional.log_softmax(
                reference.index_select(0, positions).float(), dim=-1)
            reference_probability = log_reference.exp()
        result = result + (reference_probability * (log_reference - log_student)).sum()
    return result


def weighted_objective(nll_mean, nll_tokens, kl_sum, *,
                       global_nll_tokens, global_replay_tokens, coefficient, world_size):
    """Compensate for FSDP averaging using separate global token denominators."""
    if (global_nll_tokens <= 0 or global_replay_tokens < 0 or nll_tokens < 0
            or coefficient < 0 or world_size < 1):
        raise ValueError("Invalid global token counts or regularization weights.")
    nll = nll_mean * nll_tokens * world_size / global_nll_tokens
    if global_replay_tokens == 0:
        return nll + kl_sum * 0.0
    return nll + coefficient * kl_sum * world_size / global_replay_tokens
