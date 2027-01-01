"""MOSS Base W8A8: preserve two BF16 input channels in five frozen FFN projections.

The reduction uses the original INT8 weight codes. The backward estimator already
uses all columns of that same weight, so it needs no additional gradient branch.
"""
from functools import lru_cache

import torch

from ..files import UserError
from ..models import cuda_ops
from ..models.moss_layout import SPLIT_CHANNELS as CHANNELS, SPLIT_LAYERS as LAYERS, SPLIT_SHAPE
from ..models.nvrtc import compile_kernel

_, WIDTH, HIDDEN = SPLIT_SHAPE


@lru_cache(maxsize=8)
def _compile(device):
    from .moss_split_source import ENCODE

    header = f"#define WIDTH {WIDTH}\n#define FIRST {CHANNELS[0]}\n#define SECOND {CHANNELS[1]}\n"
    with torch.cuda.device(device):
        return compile_kernel(header + ENCODE, "lp_split_encode")


@lru_cache(maxsize=8)
def _compile_decode(device):
    from .moss_split_source import DECODE

    with torch.cuda.device(device):
        return compile_kernel(DECODE, "lp_split_decode")


def _pair(x):
    a, b = CHANNELS
    return torch.stack((x[:, a], x[:, b]), dim=1)


def encode(x, kernel=None, kernels=None):
    if x.dtype != torch.bfloat16 or not x.ndim or not x.numel() or x.shape[-1] != WIDTH:
        raise UserError("MOSS 高值通道分离需要宽度为 3072 的 BF16 输入")
    flat = x.reshape(-1, WIDTH)
    rows = flat.size(0)
    if kernel is None or not x.is_cuda or x.numel() >= 2**31:
        # Keep the LoRA branch and any cached input for other users intact.
        masked = flat.clone()
        for index in CHANNELS:
            masked[:, index].zero_()
        high = _pair(flat).float()
        # The standard forward encoder ignores its weight-scale argument.
        codes, steps = cuda_ops._encode(masked, high, False, kernels)
        return codes, steps, high
    codes = flat.new_empty((rows, WIDTH), dtype=torch.int8)
    steps = flat.new_empty((rows, 1), dtype=torch.float32)
    high = flat.new_empty((rows, 2), dtype=torch.float32)
    kernel(grid=(rows, 1, 1), block=(256, 1, 1), args=[flat.contiguous(), codes, steps, high])
    return codes, steps, high


def decode(accum, steps, scale, high, columns):
    """FP32 reference for the fused epilogue. Round the combined base just once."""
    correction = high[:, :1] * columns[:, 0] + high[:, 1:] * columns[:, 1]
    return accum.float().mul_(steps).add_(correction).mul_(scale.T).bfloat16()


def _tiled(parts, high, columns, adapter, kernel):
    codes, rhs, steps, scale = parts
    out = codes.new_empty((codes.size(0), rhs.size(1)), dtype=torch.bfloat16)
    # Fast fallback keeps at most 16 MiB of INT32. Limit the pure PyTorch
    # path further because each FP32 intermediate also needs tile storage.
    tile = cuda_ops.int8_tile_rows(rhs.size(1)) if kernel else 64
    for start in range(0, codes.size(0), tile):
        r = slice(start, start + tile)
        accum = cuda_ops.int8_mm(codes[r], rhs)
        if kernel:
            pairs = rhs.size(1) // 2
            kernel(grid=((pairs + 255) // 256, accum.size(0), 1), block=(256, 1, 1),
                   args=[accum, steps[r], scale, scale.numel(), high[r], columns, out[r], pairs])
        else:
            out[r].copy_(decode(accum, steps[r], scale, high[r], columns))
        del accum
    if adapter:
        low, up, alpha, plan = adapter
        out.addmm_(low.flatten(0, -2), up.T, alpha=alpha)
        plan.fallback_calls += 1
    return out


def _check_encoder(kernel, device, kernels):
    # Check the masking and peak reduction once without sampling training RNG.
    x = torch.arange(WIDTH, device=device).remainder_(19).sub_(9).bfloat16().repeat(3, 1)
    x[0].zero_()
    x[1].zero_()
    x[1:, CHANNELS[0]] = 160
    x[1:, CHANNELS[1]] = -48
    actual = encode(x, kernel)
    expected = encode(x, None, kernels)
    return all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


class Plan:
    def __init__(self, kernel, emit=None):
        self.kernel, self.emit = kernel, emit
        self.decoder = None
        self.tried_decoder = False
        self.fused = self.tiled = 0
        self.hits = {}

    def tile_decoder(self, device):
        if self.kernel and not self.tried_decoder:
            self.tried_decoder = True
            try:
                self.decoder = _compile_decode(device)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                if self.emit:
                    self.emit("warning", message=f"高值通道还原编译失败（{type(exc).__name__}），改用分步还原")
        return self.decoder

    def bind(self, model, device):
        targets = {}
        for i in LAYERS:
            projection = model.layers[i].proj["ffn_up_gate"]
            base = getattr(projection, "base", projection)
            if (base.weight.dtype != torch.int8 or base.weight.shape != (2 * HIDDEN, WIDTH)
                    or base.rotation or base.scale is None or base.kernels is None):
                raise UserError(f"第 {i} 层不支持高值通道分离，需要未旋转的 MOSS Base INT8 投影")
            targets[i] = base
        if self.kernel and not _check_encoder(self.kernel, device, targets[LAYERS.start].kernels):
            self.kernel = None
            if self.emit:
                self.emit("warning", message="高值通道编码数值核对未通过，改用分步编码")
        for i, base in targets.items():
            # Cache just 32 KiB/layer. No retention of a prefetched weight page.
            self.hits[i] = 0
            base.channel_split = Projection(self, i, _pair(base.weight).to(device))

    def summary(self):
        calls = self.fused + self.tiled
        return dict(used=calls, calls=calls, fused=self.fused, tiled=self.tiled,
                    native_encode=self.kernel is not None, layers={str(i): n for i, n in self.hits.items()})


class Projection:
    def __init__(self, plan, index, columns):
        self.plan, self.index, self.columns = plan, index, columns

    def project(self, x, base, adapter=None, cache_rows=0):
        # The ordinary LoRA down projection may own a shared, full-input
        # encoding. Neither branch can consume the other's scale or codes.
        codes, steps, high = encode(x, self.plan.kernel, base.kernels)
        parts = cuda_ops.int8_operands(x, base, False, activation=(codes, steps))
        out = None
        if (gemm := getattr(base, "gemm_plan", None)) is not None:
            out = gemm.project(parts, base, False, adapter, 0 if base.low_vram else cache_rows,
                               split=(high, self.columns))
        if out is None:
            out = _tiled(parts, high, self.columns, adapter, self.plan.tile_decoder(x.device))
            self.plan.tiled += 1
        else:
            self.plan.fused += 1
        self.plan.hits[self.index] += 1
        return out.view(*x.shape[:-1], -1)


def enable(model, device, emit):
    try:
        kernel = _compile(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"高值通道编码编译失败（{type(exc).__name__}），改用分步编码")
        kernel = None
    plan = Plan(kernel, emit)
    plan.bind(model, device)
    return plan
