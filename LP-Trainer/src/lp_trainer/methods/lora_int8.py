"""Optional LoRA up projection fused with the frozen INT8 output conversion."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable

from ..models import cuda_ops, int8_ops
from ..models.nvrtc import compile_kernel
from ..models.quant import FrozenProjection
from .lora_source import UP

_RANKS = (16, 32, 64)


@lru_cache(maxsize=12)
def _compile(device, rank, narrow=False):
    with torch.cuda.device(device):
        return compile_kernel(f"#define RANK {rank}\n#define LP_LORA_K8 {int(narrow)}\n" + UP, "lp_lora_up")


def _launch(kernel, accum, steps, scale, low, up, out, alpha):
    rows, cols = out.shape
    # Apply the same layout to the addmm probe and real projections.
    horizontal = cols == 3072 and up.size(1) in (16, 32)
    height, width, warps = (16, 128, 8) if horizontal else (64, 16, 4)
    kernel(grid=(cols // width, (rows + height - 1) // height, 1), block=(32, warps, 1),
           args=[accum, steps, scale, int(scale.numel() > 1), low, up, out, rows, cols, float(alpha)])


def _matches_addmm(kernel, accum, out, rank, alpha):
    """Probe the installed GEMM at its real shape. Reuse the pending output as scratch."""
    rows, cols = out.shape
    if rows == 1:
        return False  # A one-row GEMV can use a different reduction order.
    rng = torch.Generator(device=out.device).manual_seed(219)
    low = torch.randn((rows, rank), device=out.device, dtype=out.dtype, generator=rng)
    up = torch.randn((cols, rank), device=out.device, dtype=out.dtype, generator=rng)
    out.zero_().addmm_(low, up.T, alpha=alpha)
    # No second full projection. Limit the BF16 comparison to 8 MiB.
    # Zero row steps isolate the up projection even when the real LoRA is
    # initialized to zero. Never change the actual activations or weights.
    if accum is None:
        # Fused GEMM has no global integer matrix. Only the addmm probe needs
        # an INT32 source, zero-valued and bounded independently of the batch.
        accum = out.new_zeros((min(rows, 128), cols), dtype=torch.int32)
    sample = out[:min(accum.size(0), max(1, 2**22 // cols))]
    check = torch.empty_like(sample)
    steps = out.new_zeros(sample.size(0), dtype=torch.float32)
    scale = out.new_ones(1, dtype=torch.float32)
    _launch(kernel, accum, steps, scale, low, up, check, alpha)
    return torch.equal(check, sample)


class _Plan:
    """Share one per-rank cache across layers of this run, never across trainings."""

    def __init__(self, kernel, emit):
        self.kernel = kernel
        self.emit = emit
        self.decisions = {}
        self.reported = set()
        self.narrow = None
        self.narrow_shapes = set()
        self.tried_narrow = False
        self.fused_calls = self.fallback_calls = 0

    def kernel_for(self, out, alpha):
        key = (*out.shape, alpha, torch.are_deterministic_algorithms_enabled())
        return self.narrow if key in self.narrow_shapes else self.kernel

    def accepts(self, accum, out, rank, alpha, *, count=True):
        rows, cols = out.shape
        key = (rows, cols, alpha, torch.are_deterministic_algorithms_enabled())
        if key not in self.decisions:
            ok = _matches_addmm(self.kernel, accum, out, rank, alpha)
            if not ok and out.is_cuda and rows >= 2048 and cols >= 8192:
                if not self.tried_narrow:
                    self.tried_narrow = True
                    try:
                        self.narrow = _compile(out.device, rank, True)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
                        self.narrow = None
                if self.narrow and _matches_addmm(self.narrow, accum, out, rank, alpha):
                    self.narrow_shapes.add(key)
                    ok = True
            self.decisions[key] = ok
            if not ok and cols not in self.reported:
                # Caption lengths vary by batch. Report one example per width
                # and keep the full call counts for the run summary.
                self.reported.add(cols)
                self.emit("lora_up_fallback", rank=rank, rows=rows, columns=cols, scale=alpha)
        if not count:
            return self.decisions[key]
        if self.decisions[key]:
            self.fused_calls += 1
            return True
        self.fallback_calls += 1
        return False


def enable(layers, device, emit):
    if device.type != "cuda":
        return
    kernels = {}
    count = 0
    for layer in layers:
        base, rank = layer.base, layer.up.shape[1]
        if (type(base) is not FrozenProjection or not base.kernels or base.weight.dtype != torch.int8
                or base.embedding or base.relative is not None or base.bias is not None or base.out_features < 2048
                or base.out_features % 16 or rank not in _RANKS):
            continue
        if rank not in kernels:
            try:
                kernels[rank] = _Plan(_compile(device, rank), emit)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                emit("warning", message=f"LoRA Rank {rank} 融合算子编译失败（{type(exc).__name__}），使用 addmm")
                kernels[rank] = None
        if kernels[rank] is not None:
            layer.int8_up = (rank, kernels[rank])
            count += 1
    if count:
        emit("lora_up", projections=count, ranks=sorted(k for k, v in kernels.items() if v is not None))


def supported(x, low, up, base, rank):
    if (not x.is_cuda or not base.training or not base.kernels or x.ndim < 2 or x.numel() == 0
            or base._forward_hooks or base._forward_pre_hooks or base._backward_hooks or base._backward_pre_hooks
            or x.dtype != torch.bfloat16 or low.dtype != x.dtype or up.dtype != x.dtype
            or low.device != x.device or up.device != x.device or not low.is_contiguous()
            or not up.is_contiguous() or low.data_ptr() % 4 or up.data_ptr() % 4
            or up.shape != (base.out_features, rank) or low.shape != (*x.shape[:-1], rank)
            or base.out_features % 16 or base.weight.shape != (base.out_features, base.in_features)):
        return False
    rows = low.numel() // rank
    return rows <= 65535 and rows * base.out_features < 2**31


def _project_tiles(parts, low, up, base, alpha, plan, cache_rows):
    """Bound INT32 even for long sequences and wide FFN projections.

    Keep the output in one contiguous BF16 allocation. Close caption lengths
    share a size class in the allocator, not a live buffer. The unused tail is
    never passed to an operation or exposed in the returned shape.
    """
    codes, rhs, steps, scale = parts
    rows, cols = codes.size(0), rhs.size(1)
    capacity = cache_rows if rows <= cache_rows <= rows + rows // 8 else rows
    out = low.new_empty((capacity, cols))[:rows]
    low = low.flatten(0, -2)
    if scale.numel() > 1 and scale.data_ptr() % 8:
        scale = scale.clone()
    # Keep the native addmm probe and fallback at the original shape. The
    # probe only reads from the current integer tile.
    tile = cuda_ops.int8_tile_rows(cols) if base.low_vram else (640 if rows > 1280 else rows)
    for start in range(0, rows, tile):
        group = slice(start, start + tile)
        accum = cuda_ops.int8_mm(codes[group], rhs)
        if not start:
            use_kernel = plan.accepts(accum, out, up.size(1), alpha)
        if use_kernel:
            _launch(plan.kernel_for(out, alpha), accum, steps[group], scale, low[group], up, out[group], alpha)
        elif int8_ops.decode(accum, steps[group], scale, False, base.kernels, 0, out=out[group]) is None:
            # Vector decode is independently optional. The scalar path can
            # still run when the vector compiler or alignment check declined.
            out[group].copy_(cuda_ops._decode(accum, steps[group], scale, False, base.kernels))
        del accum
    if not use_kernel:
        # Preserve the native full-shape reduction order on fallback.
        out.addmm_(low, up.T, alpha=alpha)
    return out


def fused(x, frozen_input, low, up, base, alpha, plan, cache_rows=0, down=None, activation=None):
    # Keep the original tensor identity for share_input. The view is only the
    # autograd edge for dX. No copy or separate quantization for each sibling.
    with torch.no_grad():
        parts = (None if getattr(base, "channel_split", None) is not None else
                 cuda_ops.int8_operands(x, base, False, activation=activation))
    return Up.apply(frozen_input, low, up, base, alpha, plan, parts, cache_rows, down)


class Up(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, low, up, base, alpha, plan, parts, cache_rows, down):
        ctx.base, ctx.alpha = base, alpha
        ctx.save_for_backward(low, up, down)
        if parts is None:
            return base.channel_split.project(x, base, (low, up, alpha, plan), cache_rows)
        cols = up.size(0)
        rows = parts[0].size(0)
        if (gemm := getattr(base, "gemm_plan", None)) is not None:
            out = gemm.project(parts, base, False, (low, up, alpha, plan), 0 if base.low_vram else cache_rows)
            if out is not None:
                return out.view(*x.shape[:-1], cols)
        if (base.low_vram and rows * cols > 2**22) or (cols == 16384 and (cache_rows or rows > 1280)):
            out = _project_tiles(parts, low, up, base, alpha, plan, 0 if base.low_vram else cache_rows)
            return out.view(*x.shape[:-1], cols)
        codes, rhs, steps, scale = parts
        accum = cuda_ops.int8_mm(codes, rhs)
        out = torch.empty_like(accum, dtype=torch.bfloat16)
        if plan.accepts(accum, out, up.size(1), alpha):
            if scale.numel() > 1 and scale.data_ptr() % 8:
                scale = scale.clone()
            _launch(plan.kernel_for(out, alpha), accum, steps, scale, low, up, out, alpha)
        else:
            # Reuse the private decoded base in-place. Neither the INT32
            # product nor any shared input activation is modified.
            del out
            out = cuda_ops._decode(accum, steps, scale, False, base.kernels)
            out.addmm_(low.flatten(0, -2), up.T, alpha=alpha)
        return out.view(*x.shape[:-1], cols)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        low, up, down = ctx.saved_tensors
        grad2 = grad.flatten(0, -2)
        dx = dlow = dup = None
        # Low remains the ordinary autograd edge to the trainable down matrix.
        if ctx.needs_input_grad[1]:
            dlow = (grad2 @ up).mul_(ctx.alpha).view_as(low)
        if ctx.needs_input_grad[2]:
            dup = (grad2.T @ low.flatten(0, -2)).mul_(ctx.alpha)
        if ctx.needs_input_grad[0]:
            prepared = ctx.base.lora_grad.prepare(dlow, down) if down is not None else None
            dx = cuda_ops.int8_product(grad, ctx.base, True, lora=prepared)
        return dx, dlow, dup, None, None, None, None, None, None
