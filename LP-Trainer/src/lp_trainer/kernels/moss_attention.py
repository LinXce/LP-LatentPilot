"""Checked, bounded-memory single-sequence MOSS attention backward."""
from collections import Counter
from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..models.nvrtc import compile_kernel
from .hardware import native_bf16


@lru_cache(maxsize=4)
def _compile(device):
    from .moss_attention_source import ADJOINT, DELTA

    with torch.cuda.device(device):
        return (compile_kernel(DELTA, "lp_row_dot"),
                *(compile_kernel(f"#define LP_KV {i}\n" + ADJOINT, "lp_attn_vjp") for i in (0, 1)))


def _forward(q, k, v):
    try:
        out, z, *_ = torch.ops.aten._scaled_dot_product_efficient_attention.default(q, k, v, None, True, 0., False)
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as exc:
        if "not supported" not in str(exc).lower() and "no viable" not in str(exc).lower():
            raise
        raise ValueError("Unsupported attention provider") from exc
    if (out.shape != q.shape or out.stride()[1:] != (128, 3072, 1) or out.dtype != q.dtype
            or z.ndim != 3 or z.shape[:2] != (1, 24) or z.size(-1) < q.size(2)
            or z.stride(-1) != 1 or z.dtype != torch.float32 or z.device != q.device):
        raise ValueError("Unexpected attention output layout")
    return out, z


def _backward(kernels, q, k, v, out, z, dy):
    dot, query, keys = kernels
    n = q.size(2)
    dy = dy.transpose(1, 2).contiguous()
    if dy.data_ptr() % 16:
        dy = dy.clone()
    delta = z.new_empty((24, n))
    dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
    dot(grid=((n + 3) // 4, 24, 1), block=(128, 1, 1), args=[out, dy, delta, n])
    grid = ((n + 63) // 64, 24, 1)
    query(grid=grid, block=(128, 1, 1), args=[q, dy, k, v, z, delta, dq, dq, n, z.stride(1)])
    keys(grid=grid, block=(128, 1, 1), args=[k, v, q, dy, z, delta, dk, dv, n, z.stride(1)])
    return dq, dk, dv


class _Single(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, plan):
        from ..models.attention import extension_cache

        ctx.plan = plan
        cache = extension_cache()
        key = ("lp_single", q.size(2), q.device)
        if cache and cache[1] and key in cache[0]:
            out, lse = (t.detach() for t in cache[0][key])
            plan.replays += 1
        else:
            out, lse = _forward(q, k, v)
            if cache and not cache[1]:
                cache[0][key] = out.detach(), lse.detach()
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        args = ctx.saved_tensors
        result = _backward(ctx.plan.kernels, *args, grad)
        ctx.plan.used += 1
        return *result, None


def verify(kernels, device):
    with torch.enable_grad(), torch.autocast(device_type="cuda", enabled=False):
        generator = torch.Generator(device=device).manual_seed(2071)
        def draw():
            return torch.randn((1, 173, 24, 128), device=device, generator=generator,
                               dtype=torch.bfloat16).transpose(1, 2)
        q, k, v, dy = (draw() for _ in range(4))
        out, z = _forward(q, k, v)
        dq, dk, dv = _backward(kernels, q, k, v, out, z, dy)
        args = tuple(x.float().requires_grad_() for x in (q, k, v))
        ref = F.scaled_dot_product_attention(*args)
        target = (ref, *torch.autograd.grad(ref, args, dy.float()))
        return torch.stack([(x.float() - y).norm() / y.norm().clamp_min(1e-6)
                            for x, y in zip((out, dq, dk, dv), target, strict=True)]).detach()


class SingleAttention:
    def __init__(self, device):
        self.kernels = None
        self.device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
        self.used = self.replays = 0
        self.fallbacks = Counter()
        self.reason = "device"
        if torch.version.hip or not native_bf16(torch.cuda.get_device_capability(device)):
            return
        try:
            kernels = _compile(self.device)
            if bool((verify(kernels, self.device) < .012).all()):
                self.kernels = kernels
            else:
                self.reason = "mismatch"
        except torch.cuda.OutOfMemoryError:
            raise
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, NotImplementedError):
            self.reason = "compiler"

    def attend(self, q, k, v):
        if not self.kernels:
            self.fallbacks[self.reason] += 1
        elif (q.ndim != 4 or q.shape[:2] != (1, 24) or q.size(3) != 128 or not 128 <= q.size(2) <= 8192
              or torch.are_deterministic_algorithms_enabled()
              or not all(t.shape == q.shape and t.stride()[1:] == (128, 3072, 1)
                         and t.device == self.device and t.dtype == torch.bfloat16
                         and not t.data_ptr() % 16 for t in (q, k, v))):
            self.fallbacks["layout"] += 1
        else:
            try:
                return _Single.apply(q, k, v, self)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ValueError, NotImplementedError):
                self.fallbacks["provider"] += 1
        return None

    def summary(self):
        return dict(used=self.used, calls=self.used + sum(self.fallbacks.values()),
                    fallbacks=dict(self.fallbacks), replayed=self.replays)
