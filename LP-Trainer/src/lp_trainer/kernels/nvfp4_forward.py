"""Opt-in compensated NVFP4 projection for training with packed weights on SM12x.

The quantizer emits X0 and the quantized residual X1. A single tiled product
accumulates both against the original checkpoint bytes. Recompute the same
BF16 matrix as the default path for dX; the trainable branch keeps its inputs.
"""

from collections import Counter
from functools import lru_cache

import torch

from ..files import UserError
from ..models import cuda_ops
from ..models.nvfp4_storage import PackedProjection, swizzle
from ..models.nvrtc import compile_kernel
from .hardware import nvfp4_forward

_LIMIT = 2**31 - 1


def encode(kernel, x):
    rows, width = x.shape
    groups = width // 16
    codes = x.new_empty((2, rows, width // 2), dtype=torch.uint8)
    factors = x.new_empty((rows,), dtype=torch.float32)
    # Only the scale tiles require padding, never the GEMM's result or input.
    scales = codes.new_empty((2, ((rows + 127) // 128) * 128 * groups))
    if rows % 128:
        scales[:, -128 * groups:].zero_()
    kernel(grid=(rows, 1, 1), block=(256, 1, 1),
           args=[x, codes[0], scales[0], factors, groups, codes[1], scales[1]])
    return codes, scales, factors


def _product(kernel, prepared, weight, scales, factor, out):
    data, steps, gain = prepared
    rows, cols = out.shape
    tiles = weight.shape[1] // 32
    kernel(grid=((rows + 127) // 128, cols // 128, 1), block=(128, 1, 1),
           args=[data[0], data[1], weight, steps[0], steps[1], scales, gain, factor, out, rows, cols, tiles])


def _probe(device, pack, gemm):
    # Cover a partial row tile, K ring wrap, all nibble values and nonuniform
    # scales. Do not advance a training generator or retain the scratch.
    from ..models.nvfp4_pack import diagnostic

    r, n, k = 129, 256, 320
    indexes = torch.arange(r * k, device=device).view(r, k)
    x = ((indexes * 29 % 47 - 23) * (1 + indexes // k % 4)).bfloat16()
    x[0].zero_()
    codes = (torch.arange(n * k // 2, device=device) * 37 % 256).byte().view(n, -1)
    s = (torch.arange(n * k // 16, device=device) * 13 % 71 + 1).view(n, -1).to(torch.float8_e4m3fn)
    factor = torch.tensor(0.015625, device=device)
    w = diagnostic(codes, s, factor)
    prepared = encode(pack, x)
    y = x.new_empty((r, n))
    _product(gemm, prepared, codes, swizzle(s), factor, y)
    reference = x.float() @ w.T
    error = (y.float() - reference).norm() / reference.norm()
    if not error.item() < .019 or y[0].count_nonzero().item():
        raise RuntimeError("NVFP4 补偿前向数值检查未通过")


@lru_cache(maxsize=8)
def _compile(device):
    from . import nvfp4_forward_source as code

    with torch.cuda.device(device), torch.no_grad():
        pack = compile_kernel(code.ENCODE, "lp_fp4_acts", arch_specific=True)
        gemm = compile_kernel(code.GEMM, "lp_nvfp4_residual", arch_specific=True)
        _probe(device, pack, gemm)
    return pack, gemm


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer, plan):
        ctx.layer = layer
        return plan.compute(x, layer)

    @staticmethod
    def backward(ctx, dy):
        return dy @ ctx.layer.matrix(dy.device, dy.dtype), None, None


def chunk_rows(cols):
    # Two half-byte operands plus 2/16 scales per element and a temporary
    # weight-scale swizzle fit inside one decoded BF16 matrix. No second
    # output buffer and no whole-batch growth for long sequences.
    return min(16384, max(128, (3 * cols // 256) * 128))


def worthwhile(rows, width, cols):
    # Short-sequence timings on the MOSS, Krea 2 and Anima shapes. Encoding
    # overhead dominates the narrow cross-attention and smaller products.
    # Keep this decision independent of transient memory and cache state.
    return rows >= 512 and min(width, cols) >= 1536 and rows * width * cols >= 7 * 2**30


class Plan:
    def __init__(self, device, pack, gemm):
        self.device = device
        self.pack, self.gemm = pack, gemm
        self.used = self.shared = self.chunks = 0
        self.fallbacks = Counter()

    def linear(self, x, layer):
        reason = self.reject(x, layer)
        if reason:
            self.fallbacks[reason] += 1
            return None
        return _Product.apply(x, layer, self)

    def reject(self, x, layer):
        if (x.dtype != torch.bfloat16 or x.device != self.device or x.is_inference()
                or x.ndim < 2 or x.size(-1) != layer.in_features or not x.is_contiguous()
                or x.data_ptr() % 16 or torch.are_deterministic_algorithms_enabled()):
            return "layout"
        rows = x.numel() // x.size(-1)
        if not worthwhile(rows, layer.in_features, layer.out_features):
            return "rows"
        if (rows > 65535 or rows * layer.out_features > _LIMIT or x.numel() > _LIMIT):
            return "shape"
        return None

    def _input(self, group, x, flat):
        if group is None:
            return encode(self.pack, flat)
        key = (x._version, "nvfp4", id(self))
        if group.key != key:
            group.key = group.pair = None
            group.pair = encode(self.pack, flat)
            group.key = key
        else:
            self.shared += 1
        return group.pair

    def compute(self, x, layer):
        w, block = layer.packed(x.device)
        scales = swizzle(block)
        flat = x.view(-1, x.size(-1))
        rows, cols = flat.size(0), layer.out_features
        result = flat.new_empty((rows, cols))
        chunk = chunk_rows(cols)
        group = cuda_ops.input_group(x) if rows <= chunk else None
        for first in range(0, rows, chunk):
            part = slice(first, first + chunk)
            entry = self._input(group, x, flat[part])
            _product(self.gemm, entry, w, scales, layer.forward_factor, result[part])
            del entry
            self.chunks += 1
        self.used += 1
        return result.view(*x.shape[:-1], cols)

    def summary(self):
        return dict(used=self.used, calls=self.used + sum(self.fallbacks.values()), shared=self.shared,
                    chunks=self.chunks, fallbacks=dict(self.fallbacks))


def supported(layer):
    return (isinstance(layer, PackedProjection) and layer.in_features >= 128
            and layer.in_features % 64 == 0 and layer.out_features % 128 == 0
            and 0 < layer.out_features <= 65536 and layer.in_features <= 65536
            and layer.weight.numel() <= _LIMIT and layer.weight.is_contiguous()
            and layer.weight.data_ptr() % 16 == 0 and layer.block.is_contiguous()
            and layer.block.data_ptr() % 4 == 0)


def enable(model, device, emit):
    """Reject an unsupported explicit precision before the first optimizer step."""
    available = device.type == "cuda" and not torch.version.hip
    if not available or not nvfp4_forward(torch.cuda.get_device_capability(device)):
        raise UserError("NVFP4 补偿前向需要 SM 12.0 或 12.1，请关闭该选项")
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    layers = [layer for layer in model.modules() if supported(layer)]
    if not layers:
        raise UserError("未找到兼容的四位投影，请关闭 NVFP4 补偿前向")
    try:
        plan = Plan(device, *_compile(device))
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, ValueError, TypeError, AttributeError, OSError, ImportError) as exc:
        raise UserError(f"本机四位算子编译或校验失败（{type(exc).__name__}），请关闭 NVFP4 补偿前向") from exc
    for layer in layers:
        # Never move a host scalar synchronously on the training hot path.
        layer.forward_factor = layer.factor.to(device)
        layer.nvfp4_forward = plan
    emit("nvfp4_forward", projections=len(layers))
    return plan
