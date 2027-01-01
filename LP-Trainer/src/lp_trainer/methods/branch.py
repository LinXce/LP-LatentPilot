"""Training-only regularization and compute precision of the residual branch."""

import torch


def compute_dtype(precision):
    # Auto uses the actual input, including any FP32 islands in a BF16 backbone.
    return {"auto": None, "fp32": torch.float32, "bf16": torch.bfloat16}[precision]


def mask_residual(low, rank_dropout, module_dropout):
    """Share each rank mask across tokens and LoKr factors. Never sync the host for a draw."""
    if rank_dropout:
        dims = [1] * low.ndim
        if low.ndim > 1:
            dims[0] = low.shape[0]
        dims[-1] = low.shape[-1]
        mask = low.new_empty(dims).bernoulli_(1. - rank_dropout)
        low = low * mask.div_(1. - rank_dropout)
    if module_dropout:
        low = low * low.new_empty(()).bernoulli_(1. - module_dropout)
    return low
