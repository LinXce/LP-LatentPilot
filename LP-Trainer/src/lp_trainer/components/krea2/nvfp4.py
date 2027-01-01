"""Frozen Krea NVFP4 storage. Decode only one projection and rematerialize it for dX."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from ...files import UserError
from ...models.nvrtc import compile_kernel
from ...models.quant import FrozenProjection

# E2M1 magnitudes from the NVFP4 format. Packed checkpoints put the even column
# in the high half byte. Krea's tensor cores use 16 columns per E4M3 scale.
_MAGNITUDES = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def unpack_scales(block_scale):
    """Convert aligned cuBLAS 128-row × 4-scale tiles to one byte per logical group."""
    rows, groups = block_scale.shape
    tiles = block_scale.view(torch.uint8).view(rows // 128, groups // 4, 32, 4, 4)
    return tiles.permute(0, 3, 2, 1, 4).reshape(rows, groups).contiguous()


@lru_cache(maxsize=8)
def _pairs(device, dtype):
    with torch.inference_mode(False):
        values = torch.tensor(_MAGNITUDES, dtype=dtype, device=device)
        codes = torch.cat((values, -values))
        return torch.cartesian_prod(codes, codes)


# A table for each frozen matrix folds E2M1, group and tensor scaling into
# BF16. The kernel needs only two byte reads, two lookups and one packed store.
_UNPACK = r"""
extern "C" __global__ void k2_unpack(const unsigned char *data, const unsigned char *scales,
                                     const unsigned short *table, unsigned int *dst, int count) {
    int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair < count) {
        unsigned int byte = data[pair];
        unsigned int base = 16u * (scales[pair / 8] & 127u);
        unsigned int first = table[base + (byte >> 4)];
        unsigned int second = table[base + (byte & 15u)];
        dst[pair] = first | (second << 16);
    }
}
"""


@lru_cache(maxsize=4)
def _compile(device):
    with torch.cuda.device(device):
        return compile_kernel(_UNPACK, "k2_unpack")


def enable_fast_decode(model, device, emit):
    layers = [layer for layer in model.modules() if isinstance(layer, PackedProjection)]
    if not layers or device.type != "cuda":
        return False
    try:
        kernel = _compile(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"NVFP4 解码加速不可用（{type(exc).__name__}），使用分片解码")
        return False
    for layer in layers:
        layer.enable_kernel(device, kernel)
    return True


class PackedProjection(FrozenProjection):
    """A logical [out, in] projection remains two codes per byte between matmuls."""

    def __init__(self, weight, *, block_scale, tensor_scale, dtype):
        if (weight.dtype != torch.uint8 or weight.ndim != 2 or weight.size(0) % 128
                or weight.size(1) % 32 or not weight.numel()
                or block_scale.shape != (weight.size(0), weight.size(1) // 8)
                or block_scale.dtype != torch.float8_e4m3fn
                or tensor_scale.numel() != 1 or tensor_scale.dtype != torch.float32):
            raise UserError("Krea 2 的 NVFP4 权重或比例维度异常")
        if (not torch.isfinite(tensor_scale).all() or tensor_scale.item() < 0
                or block_scale.view(torch.uint8).amax().item() >= 127):
            raise UserError("NVFP4 比例应当为有限的非负数")
        super().__init__(weight, dtype=dtype)
        self.in_features *= 2
        self.register_buffer("block", unpack_scales(block_scale))
        self.register_buffer("factor", tensor_scale.reshape(()))
        self.register_buffer("table", None, persistent=False)
        self.unpack = None

    def enable_kernel(self, device, kernel):
        codes = _pairs(device, torch.bfloat16)[:16, 1]
        levels = torch.arange(128, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn)
        scaled = self.factor.to(device=device, dtype=torch.bfloat16) * levels.bfloat16()
        self.table = (scaled[:, None] * codes).contiguous()
        self.unpack = kernel

    def matrix(self, device, dtype):
        data = self.stored_weight(device)
        block = self.block.to(device)
        dense = torch.empty(self.out_features, self.in_features, device=device, dtype=dtype)
        if (self.unpack is not None and data.is_cuda and dtype == torch.bfloat16
                and self.table.device == data.device and data.is_contiguous() and data.numel() < 2**31):
            self.unpack(grid=((data.numel() + 255) // 256, 1, 1), block=(256, 1, 1),
                        args=[data, block, self.table, dense, data.numel()])
            return dense
        # The portable path also provides FP32 matrices for SVD. Bound all
        # indexing and multiplication temporaries to a few MiB per chunk.
        pairs = _pairs(data.device, dtype)
        scale = self.factor.to(device=device, dtype=dtype)
        chunk = max(1, 2**22 // self.in_features)
        for i in range(0, self.out_features, chunk):
            rows = slice(i, i + chunk)
            values = F.embedding(data[rows].int(), pairs).view(-1, self.in_features // 16, 16)
            scales = block[rows].view(torch.float8_e4m3fn).to(dtype) * scale
            dense[rows].copy_(values.mul_(scales.unsqueeze(-1)).flatten(1))
        return dense
