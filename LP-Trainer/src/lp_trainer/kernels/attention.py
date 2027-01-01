"""SDPA preference and a bounded sample of the training worker's dispatch."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

_ACTIVE = ContextVar("lp_sdpa_plan", default=None)
_BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "math": SDPBackend.MATH,
}


class _Observe(TorchDispatchMode):
    """Observe inside one SDPA call. Do not intercept the rest of the model."""
    result = "unknown"

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func == torch.ops.aten._scaled_dot_product_cudnn_attention.default:
            self.result = "cudnn"
        elif func == torch.ops.aten._scaled_dot_product_flash_attention.default:
            self.result = "flash"
        elif func == torch.ops.aten._scaled_dot_product_efficient_attention.default:
            self.result = "efficient"
        elif func == torch.ops.aten.bmm.default and self.result == "unknown":
            self.result = "math"
        return out


class Attention:
    def __init__(self, preference="auto"):
        self.preference = preference
        self.observed = Counter()
        self.signatures = set()

    def priority(self):
        order = list(_BACKENDS.values())
        if self.preference in _BACKENDS:
            preferred = _BACKENDS[self.preference]
            order.remove(preferred)
            order.insert(0, preferred)
        return order

    @contextmanager
    def select(self):
        # Give PyTorch all fallbacks: masks, GQA and head widths may require a
        # different backend in another layer of the very same training run.
        token = _ACTIVE.set(self)
        try:
            with sdpa_kernel(self.priority(), set_priority=True):
                yield
        finally:
            _ACTIVE.reset(token)

    def summary(self):
        return dict(preference=self.preference, probes=len(self.signatures), observed=dict(self.observed))


def sdpa(q, k, v, attn_mask=None, *, enable_gqa=False):
    plan = _ACTIVE.get()
    if plan is not None and q.is_cuda and len(plan.signatures) < 16:
        key = q.shape, k.shape, q.dtype, attn_mask is not None, enable_gqa, q.requires_grad
        if key not in plan.signatures:
            plan.signatures.add(key)
            with _Observe() as probe:
                result = F.scaled_dot_product_attention(q, k, v, attn_mask, enable_gqa=enable_gqa)
            plan.observed[probe.result] += 1
            return result
    return F.scaled_dot_product_attention(q, k, v, attn_mask, enable_gqa=enable_gqa)
