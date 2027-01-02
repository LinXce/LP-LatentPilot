"""SDPA preference and a bounded sample of the training worker's dispatch."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._python_dispatch import TorchDispatchMode

from . import flash_varlen, moss_varlen
from .hardware import moss_query_rows, tuned_moss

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


def _aligned_rows(rows):
    return rows + (-rows) % 64


class Attention:
    @classmethod
    def for_run(cls, cfg, device):
        # cuDNN builds separate execution plans for each unseen shape. Only
        # change the automatic path on the tested non-Flash CUDA configuration.
        from .registry import MOSS

        r = cfg["runtime"]
        preference = r.get("attention_backend", "auto")
        optimize = (preference == "auto" and cfg["components"]["base_model"] in MOSS
                    and r.get("compute_mode") == "fast_int8" and device.type == "cuda"
                    and not torch.version.hip and tuned_moss(torch.cuda.get_device_capability(device))
                    and torch.backends.cudnn.is_available()
                    and not torch.backends.cuda.is_flash_attention_available())
        plan = cls(preference, optimize_moss=optimize, fuse_query=r.get("kernel_mode") == "experimental")
        plan.variable_moss = plan.fuse_query and not r.get("low_vram")
        return plan

    def __init__(self, preference="auto", *, optimize_moss=False, fuse_query=False):
        self.preference = preference
        self.observed = Counter()
        self.signatures = set()
        self.optimize_moss = optimize_moss and preference == "auto"
        self.fuse_query = self.optimize_moss and fuse_query
        self.aligned = self.short = self.multibatch = 0
        self.fused_queries = 0
        self.variable_moss = False
        self.flash_plan = self.single_plan = None
        self.variable_calls = self.removed_keys = 0

    @staticmethod
    def prepare_mask(mask, image_tokens, lengths):
        return moss_varlen.prepare(mask, image_tokens, lengths)

    def training_mask(self, mask, image_tokens, lengths, *, offload):
        packed = self.flash_plan and self.flash_plan.op
        if not packed and (offload or not self.variable_moss):
            return mask
        spec = self.prepare_mask(mask, image_tokens, lengths)
        if packed and isinstance(spec, moss_varlen.Segments):
            return flash_varlen.pack_spec(*spec)
        return spec

    def query_tail(self, q, k, v, heads, mask):
        """Offer Q-only alignment before MOSS splits the projected channels."""
        if self.single_plan and self.single_plan.kernels and q.requires_grad:
            return 0
        if (self.fuse_query and mask is None and heads == 24 and q.is_cuda
                and q.ndim == 3 and q.shape == k.shape == v.shape
                and q.size(0) == 1 and q.size(2) == 3072 and 2048 <= q.size(1) <= 65535
                and q.device == k.device == v.device and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and torch.is_grad_enabled() and not torch.are_deterministic_algorithms_enabled()):
            return _aligned_rows(q.size(1)) - q.size(1)
        return 0

    def query_rows(self, rows, batch_size=1):
        """Upper bound retained by a cropped SDPA output for this bucket."""
        return moss_query_rows(rows, batch_size) if self.optimize_moss else rows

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
        report = dict(preference=self.preference, probes=len(self.signatures), observed=dict(self.observed))
        if self.optimize_moss:
            report.update(aligned_queries=self.aligned, short_sequences=self.short)
            if self.fused_queries:
                report["fused_queries"] = self.fused_queries
            if self.multibatch:
                report["multibatch_queries"] = self.multibatch
            if self.variable_calls:
                report.update(variable_calls=self.variable_calls, removed_keys=self.removed_keys)
        return report


def _key_padding(mask, q):
    # MOSS supplies a broadcast boolean mask over keys. A query-specific
    # mask must keep its original sequence shape and native dispatch.
    return (mask is None or (q.size(0) > 1 and mask.dtype == torch.bool
                             and mask.shape == (q.size(0), 1, 1, q.size(2))))


def sdpa(q, k, v, attn_mask=None, *, enable_gqa=False, plan=None):
    plan = plan or _ACTIVE.get()
    if isinstance(attn_mask, flash_varlen.Packed):
        if plan is not None and plan.flash_plan and not enable_gqa:
            out = plan.flash_plan.attend(q, k, v, attn_mask)
            if out is not None:
                return out
        attn_mask = attn_mask.mask
    segments = None
    if isinstance(attn_mask, moss_varlen.Segments):
        attn_mask, segments = attn_mask
    if (plan is not None and getattr(plan, "single_plan", None) and not enable_gqa and attn_mask is None
            and torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)):
        single = plan.single_plan.attend(q, k, v)
        if single is not None:
            return single
    if (plan is not None and plan.optimize_moss and q.is_cuda and not enable_gqa
            and q.ndim == 4 and q.shape == k.shape == v.shape and q.size(0) > 0 and q.size(1) == 24
            and _key_padding(attn_mask, q)
            and q.size(3) == 128 and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and torch.is_grad_enabled() and not torch.are_deterministic_algorithms_enabled()):
        length = q.size(2)
        frozen = not (q.requires_grad or k.requires_grad or v.requires_grad)
        if 0 < length <= 512 and frozen and q.size(0) == 1:
            # Tiny text-only attention: avoid building a new cuDNN graph for
            # each caption length. Keep all native fallbacks in the priority list.
            order = plan.priority()
            order.remove(SDPBackend.EFFICIENT_ATTENTION)
            plan.short += 1
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, *order], set_priority=True):
                return _dispatch(plan, q, k, v, None, False)
        if 2048 <= length <= 65535:
            if segments and plan.variable_moss and len(segments) == q.size(0) and max(segments) == length:
                plan.variable_calls += 1
                plan.removed_keys += length * q.size(0) - sum(segments)
                plan.multibatch += 1
                plan.aligned += int(length % 64 != 0)
                return moss_varlen.segmented(q, k, v, segments,
                                             lambda x, y, z: _dispatch(plan, x, y, z, None, False))
            return _aligned(plan, q, k, v, frozen, attn_mask)
    return _dispatch(plan, q, k, v, attn_mask, enable_gqa)


def _aligned(plan, q, k, v, frozen, attn_mask=None):
    # A query never attends to another query. Pad only Q in BSHD layout:
    # no extra K/V tokens, softmax terms or gradient contributions. Each
    # image keeps its original key padding, including on checkpoint replay.
    length = q.size(2)
    if q.size(0) > 1:
        plan.multibatch += 1
    if tail := _aligned_rows(length) - length:
        q = F.pad(q.transpose(1, 2), (0, 0, 0, 0, 0, tail)).transpose(1, 2)
        plan.aligned += 1
    return _dispatch_aligned(plan, q, k, v, frozen, length, attn_mask)


def aligned_moss_query(plan, q, k, v):
    """The fused RMSNorm/rotary kernel wrote zeros to the extra Q rows."""
    plan.aligned += 1
    plan.fused_queries += 1
    frozen = not (q.requires_grad or k.requires_grad or v.requires_grad)
    return _dispatch_aligned(plan, q, k, v, frozen, k.size(2), None)


def _dispatch_aligned(plan, q, k, v, frozen, length, attn_mask):
    if frozen:
        # Request the same cuDNN training plan in the frozen prefix and
        # adapted suffix. The temporary leaf is not connected to the model.
        q = q.detach().requires_grad_()
    out = _dispatch(plan, q, k, v, attn_mask, False)
    if frozen:
        out = out.detach()
    return out[:, :, :length] if q.size(2) != length else out


def _dispatch(plan, q, k, v, attn_mask, enable_gqa):
    if plan is not None and q.is_cuda and len(plan.signatures) < 16:
        key = q.shape, k.shape, q.dtype, attn_mask is not None, enable_gqa, q.requires_grad
        if key not in plan.signatures:
            plan.signatures.add(key)
            with _Observe() as probe:
                result = F.scaled_dot_product_attention(q, k, v, attn_mask, enable_gqa=enable_gqa)
            plan.observed[probe.result] += 1
            return result
    return F.scaled_dot_product_attention(q, k, v, attn_mask, enable_gqa=enable_gqa)
