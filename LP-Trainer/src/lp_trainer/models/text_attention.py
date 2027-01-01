"""Bound temporary storage in the grouped-query attention of long Qwen prompts."""

from contextlib import nullcontext

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


def attention_context(device, length):
    # Ordinary captions never pay the Python dispatch overhead.
    if device.type == "cuda" and length >= 2048:
        return GroupedAttention()
    return nullcontext()


def _supported(args, kwargs):
    if (len(args) != 3 or not kwargs.get("enable_gqa") or kwargs.get("attn_mask") is not None
            or kwargs.get("dropout_p", 0) or not kwargs.get("is_causal") or torch.is_grad_enabled()):
        return False
    q, k, v = args
    return (q.ndim == k.ndim == v.ndim == 4 and q.size(0) == k.size(0) == v.size(0) == 1
            and q.size(2) == k.size(2) == v.size(2) and k.size(1) == v.size(1)
            and q.size(1) > k.size(1) > 1 and q.size(1) % k.size(1) == 0)


class GroupedAttention(TorchFunctionMode):
    """Apply native SDPA to independent KV groups, with the entire sequence intact.

    Each native call retains the original Q:KV ratio, dtype, scale and causal
    flag. Splitting individual query heads can change the selected CUDA kernel.
    The mode is local to one inference call, with no process-wide replacement.
    """

    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention or not _supported(args, kwargs):
            return func(*args, **kwargs)
        query, key, value = args
        width = query.size(1) // key.size(1)
        chunks = []
        for i in range(key.size(1)):
            q = query[:, i * width:(i + 1) * width]
            chunks.append(func(q, key[:, i:i + 1], value[:, i:i + 1], **kwargs))
        self.calls += 1
        return torch.cat(chunks, dim=1)
