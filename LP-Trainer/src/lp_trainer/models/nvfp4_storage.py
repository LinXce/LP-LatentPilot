"""Frozen block-scaled NVFP4 storage. Decode only one projection and rematerialize it for dX."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from ..files import UserError
from ..kernels.hardware import native_bf16
from . import nvfp4_decode
from .quant import FrozenProjection

# E2M1 magnitudes from the NVFP4 format. Packed checkpoints put the even column
# in the high half byte. Groups use 16 columns per E4M3 scale.
_MAGNITUDES = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def unpack_scales(block_scale):
    """Convert aligned cuBLAS 128-row × 4-scale tiles to one byte per logical group."""
    rows, groups = block_scale.shape
    tiles = block_scale.view(torch.uint8).view(rows // 128, groups // 4, 32, 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape(rows, groups).contiguous()


def swizzle(scales):
    """Inverse of unpack_scales for checkpoint exports and native GEMM."""
    rows, groups = scales.shape
    tiles = scales.view(torch.uint8).view(rows // 128, 4, 32, groups // 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape(rows, groups).contiguous()


@lru_cache(maxsize=8)
def _pairs(device, dtype):
    with torch.inference_mode(False):
        values = torch.tensor(_MAGNITUDES, dtype=dtype, device=device)
        codes = torch.cat((values, -values))
        return torch.cartesian_prod(codes, codes)


def enable_fast_decode(model, device, emit, *, usage=None):
    layers = [layer for layer in model.modules() if isinstance(layer, PackedProjection)]
    if not layers or device.type != "cuda" or torch.version.hip:
        return False
    try:
        if not native_bf16(torch.cuda.get_device_capability(device)):
            return False
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        kernel = nvfp4_decode.program(device)
        tables = list(nvfp4_decode.tables(layers, device))
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"NVFP4 解码加速不可用（{type(exc).__name__}），使用分片解码")
        return False
    for layer, table in tables:
        layer.unpack = kernel
        layer.table = table
        layer.decode_usage = usage
    return True


class PackedProjection(FrozenProjection):
    """A logical [out, in] projection remains two codes per byte between matmuls."""

    def __init__(self, weight, *, block_scale, tensor_scale, dtype, logical=False):
        if (weight.dtype != torch.uint8 or weight.ndim != 2 or weight.size(0) % 128
                or weight.size(1) % 32 or not weight.numel()
                or block_scale.shape != (weight.size(0), weight.size(1) // 8)
                or block_scale.dtype != torch.float8_e4m3fn
                or tensor_scale.numel() != 1 or tensor_scale.dtype != torch.float32):
            raise UserError("NVFP4 权重或比例维度异常")
        if (not torch.isfinite(tensor_scale).all() or tensor_scale.item() < 0
                or block_scale.view(torch.uint8).amax().item() >= 127):
            raise UserError("NVFP4 比例应当为有限的非负数")
        super().__init__(weight, dtype=dtype)
        self.in_features *= 2
        self.register_buffer("block", block_scale.view(torch.uint8) if logical else unpack_scales(block_scale))
        self.register_buffer("factor", tensor_scale.reshape(()))
        self.register_buffer("table", None, persistent=False)
        self.unpack = None
        self.decode_usage = None
        self.nvfp4_forward = None

    def forward(self, x, *, pre_rotated=False):
        if self.nvfp4_forward is not None and self.training and torch.is_grad_enabled():
            y = self.nvfp4_forward.linear(x, self)
            if y is not None:
                return y
        return super().forward(x, pre_rotated=pre_rotated)

    def packed(self, device):
        data = self.stored_weight(device)
        if self.page is not None:
            window, layer, offset = self.page
            block = window.resolve(layer, offset + self.weight.numel(), self.block, device)
        else:
            block = self.block.to(device)
        return data, block

    def decoded_rows(self, rows, device):
        data = self.weight[rows].to(device)
        block = self.block[rows].to(device)
        return self._values(data, block, _pairs(data.device, torch.float32), self.factor.to(device))

    def _values(self, data, block, pairs, scale):
        values = F.embedding(data.int(), pairs).view(-1, self.in_features // 16, 16)
        scales = block.view(torch.float8_e4m3fn).to(scale.dtype) * scale
        return values.mul_(scales.unsqueeze(-1)).flatten(1)

    def matrix(self, device, dtype):
        data, block = self.packed(device)
        dense = torch.empty(self.out_features, self.in_features, device=device, dtype=dtype)
        if (self.unpack is not None and data.is_cuda and dtype == torch.bfloat16
                and self.table.device == data.device and self.table.dtype == dtype
                and data.is_contiguous() and block.is_contiguous() and data.numel() < 2**31
                and not data.data_ptr() % 4):
            nvfp4_decode.unpack(self.unpack, data, block, self.table, dense)
            if self.decode_usage is not None and self.training:
                self.decode_usage.used += 1
            return dense
        if self.decode_usage is not None and self.training and data.is_cuda:
            self.decode_usage.skipped += 1
        # The portable path also provides FP32 matrices for SVD. Bound all
        # indexing and multiplication temporaries to a few MiB per chunk.
        pairs = _pairs(data.device, dtype)
        scale = self.factor.to(device=device, dtype=dtype)
        chunk = max(1, 2**22 // self.in_features)
        for i in range(0, self.out_features, chunk):
            rows = slice(i, i + chunk)
            dense[rows].copy_(self._values(data[rows], block[rows], pairs, scale))
        return dense
