"""First-order KL with bounded saved activations and exact chunk recomputation.

The value and each chunk's gradient use the same float32 PyTorch expression as
retention.forward_kl_sum. Backward recomputes one detached chunk at a time and
copies its gradient into disjoint rows, avoiding one full-logit index-select
backward buffer per chunk. Higher-order derivatives are deliberately unsupported.
"""

_FUNCTION = None


def function_class():
    global _FUNCTION
    if _FUNCTION is not None:
        return _FUNCTION
    import torch
    import torch.nn.functional as functional

    class RecomputedKL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, student, reference, mask, chunk_size):
            batch, length, vocabulary = student.shape
            selected = mask[:, 1:].reshape(-1).nonzero(as_tuple=False).flatten()
            positions = selected // (length - 1) * length + selected % (length - 1)
            flat_student = student.reshape(-1, vocabulary)
            flat_reference = reference.detach().reshape(-1, vocabulary)
            # Preserve the reference implementation's connected-zero value,
            # including its handling of nonfinite logits.
            value = student.sum(dtype=torch.float32) * 0.0
            for index in positions.split(chunk_size):
                log_student = functional.log_softmax(
                    flat_student.index_select(0, index).float(), dim=-1)
                log_reference = functional.log_softmax(
                    flat_reference.index_select(0, index).float(), dim=-1)
                value = value + (log_reference.exp() * (log_reference - log_student)).sum()
            ctx.save_for_backward(student.detach(), reference.detach(), positions)
            ctx.chunk_size = chunk_size
            return value

        @staticmethod
        def backward(ctx, upstream):
            if torch.is_grad_enabled():
                raise RuntimeError("Recomputed KL supports first-order derivatives only.")
            student, reference, positions = ctx.saved_tensors
            vocabulary = student.shape[-1]
            flat_student = student.reshape(-1, vocabulary)
            flat_reference = reference.reshape(-1, vocabulary)
            gradient = torch.zeros(student.shape, dtype=student.dtype, device=student.device)
            flat_gradient = gradient.reshape(-1, vocabulary)
            for index in positions.split(ctx.chunk_size):
                with torch.no_grad():
                    log_reference = functional.log_softmax(
                        flat_reference.index_select(0, index).float(), dim=-1)
                    reference_probability = log_reference.exp()
                with torch.enable_grad():
                    chunk = flat_student.index_select(0, index).float().detach().requires_grad_()
                    log_student = functional.log_softmax(chunk, dim=-1)
                    value = (reference_probability * (log_reference - log_student)).sum()
                    result, = torch.autograd.grad(value, chunk, grad_outputs=upstream,
                                                  create_graph=False)
                flat_gradient.index_copy_(0, index, result.to(student.dtype))
            return gradient, None, None, None

    _FUNCTION = RecomputedKL
    return _FUNCTION


def forward_kl_sum_recompute(student, reference, mask, *, chunk_size=128):
    import torch
    if (student.ndim != 3 or student.shape != reference.shape or student.shape[1] < 2
            or tuple(mask.shape) != tuple(student.shape[:2])
            or mask.dtype != torch.bool or chunk_size < 1
            or student.device != reference.device or student.device != mask.device):
        raise ValueError("KL shapes, devices, Boolean mask or chunk size differ.")
    return function_class().apply(student, reference, mask, chunk_size)
