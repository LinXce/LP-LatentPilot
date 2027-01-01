"""Frozen, optionally paged or packed projections. No custom CUDA extension required."""

import torch
from torch import nn
from torch.nn import functional as F

from ..files import UserError
from . import int8_ops

# Older callers and the runtime must share one device-local rotation cache.
_rotation = int8_ops.rotation_matrix
rotate_groups = int8_ops.rotate_groups


def compress(weight, precision, *, scratch_device=None):
    """Quantize rows on the requested scratch device, keeping output at the source."""
    if precision not in ("int8", "fp8"):
        raise UserError(f"未知底模存储精度 {precision}")
    dtype = torch.int8 if precision == "int8" else torch.float8_e4m3fn
    bound = 127 if precision == "int8" else 448
    # A single Krea FFN matrix is more than 100M elements. Bound FP32
    # scratch independently of its height. Preserve mmap-backed float sources.
    chunk_rows = max(1, 2**22 // weight.size(1))
    scale = torch.empty((weight.size(0), 1), dtype=torch.float32, device=weight.device)
    codes = torch.empty_like(weight, dtype=dtype, memory_format=torch.contiguous_format)
    # A synchronous fused device/dtype conversion may expand on the CPU.
    # Transfer half-width rows first, then use the same FP32 math on CUDA.
    move_half = (scratch_device is not None and weight.device.type == "cpu"
                 and torch.device(scratch_device).type == "cuda"
                 and weight.dtype in (torch.bfloat16, torch.float16))
    for start in range(0, weight.size(0), chunk_rows):
        section = slice(start, start + chunk_rows)
        if move_half:
            values = weight[section].to(device=scratch_device).float()
        else:
            values = weight[section].to(device=scratch_device or weight.device, dtype=torch.float32, copy=True)
        steps = values.abs().amax(1, keepdim=True).clamp_min_(1e-12).div_(bound)
        values.div_(steps).clamp_(-bound, bound)
        if precision == "int8":
            values.round_()
        codes[section].copy_(values.to(dtype))
        scale[section].copy_(steps)
        del values, steps
    return codes, scale


def unpack_w4(packed, relative, levels):
    """Comfy W4A8 puts the even column in the low half-byte."""
    raw = packed.view(torch.uint8)
    indices = torch.stack((raw & 15, raw >> 4), dim=-1).int()
    codes = levels.float()[indices].view(*relative.shape, -1)
    return codes.mul_(relative.float().unsqueeze(-1)).round_().clamp_(-127, 127).flatten(1)


def unpack_w6(packed, relative):
    """Rejoin the four-bit and two-bit planes, then map to the signed INT8 grid."""
    raw = packed.view(torch.uint8)
    plane = raw.size(1) // 3
    lo, hi = raw.split((2 * plane, plane), dim=1)
    values = torch.stack((lo & 15, lo >> 4), dim=-1).view(*hi.shape, 4)
    for slot in range(4):
        values[..., slot].bitwise_or_(((hi >> (slot * 2)) & 3) << 4)
    signed = values.float().sub_(32).view(*relative.shape, -1)
    # Integer zero has a single representation, including rounded negatives.
    return signed.mul_(relative.float().unsqueeze(-1)).round_().clamp_(-127, 127).add_(0.).flatten(1)


def grouped_width(packed_width, levels):
    # A uniform W4 codebook is materialized by the loader. W6 has no LUT.
    return packed_width * 2 if levels is not None else packed_width * 4 // 3


class _Matmul(torch.autograd.Function):
    """Re-materialize one frozen matrix for dX, never retain its expanded copy."""

    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        return F.linear(x, module.matrix(x.device, x.dtype))

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.module.matrix(grad.device, grad.dtype), None


class FrozenProjection(nn.Module):
    bias = None

    def __init__(self, weight, *, scale=None, rotation=0, relative=None, levels=None,
                 embedding=False, dtype=torch.bfloat16):
        super().__init__()
        self.embedding = embedding
        self.kernels = None
        self.int8_decoder = None
        self.fp8_decoder = None
        self.fp8_plan = None
        self.w4_decoder = None
        self.grouped_plan = None
        self.page = None
        self.low_vram = False
        self.compute_dtype = dtype
        self.rotation = rotation
        self.out_features, self.in_features = weight.shape
        if relative is not None:
            self.in_features = grouped_width(self.in_features, levels)
        self.register_buffer("weight", weight)
        self.register_buffer("scale", None if scale is None else scale.float().reshape(-1, 1))
        self.register_buffer("relative", relative)
        self.register_buffer("levels", levels)

    def stored_weight(self, device):
        return self._transfer(self.weight, device)

    def _transfer(self, data, device):
        if self.page is None:
            return data.to(device, non_blocking=self.low_vram and device.type == "cuda")
        window, layer, offset = self.page
        return window.resolve(layer, offset, data, device)

    def _decode_int8(self, codes, scale, out):
        decoder = self.int8_decoder
        if decoder is not None and decoder.accepts(codes, scale, out):
            decoder.unpack(codes, scale, out)
            return out
        return torch.mul(codes, scale, out=out)

    def decoded_rows(self, rows, device):
        """FP32 logical weights in the stored rotation basis, for row statistics."""
        values = self.weight[rows].to(device)
        if self.relative is not None:
            relative = self.relative[rows].to(device)
            values = (unpack_w4(values, relative, self.levels.to(device)) if self.levels is not None
                      else unpack_w6(values, relative))
        values = values.float()
        if self.scale is not None:
            scale = self.scale if self.scale.numel() == 1 else self.scale[rows]
            values = values * scale.to(device)
        return values

    def _large_byte_weight(self):
        return (self.weight.device.type == "cpu" and self.weight.nbytes > 2**24
                and self.scale is not None and self.relative is None
                and self.weight.dtype in (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2))

    def direct_transfer_size(self):
        """The GEMMs request whole codes. The BF16 path only requests a row slice."""
        if (type(self) is FrozenProjection and self._large_byte_weight()
                and self.kernels is None and self.fp8_plan is None):
            return max(2**23, self.in_features)
        return self.weight.nbytes

    def _stream_bytes(self, device, dtype):
        # Dequantize host rows directly into the final dense weight. Keep
        # the original full-shape linear/dX reduction and its precision.
        result = torch.empty(self.weight.shape, dtype=dtype, device=device)
        scale = self.scale.to(device)
        rows = max(1, 2**23 // self.in_features)
        for start in range(0, self.out_features, rows):
            r = slice(start, start + rows)
            codes = self._transfer(self.weight[r], device)
            scales = scale if scale.numel() == 1 else scale[r]
            if codes.dtype == torch.int8:
                self._decode_int8(codes, scales, result[r])
            else:
                self._decode_fp8(codes, scales, dtype, result[r])
            del codes
        return result

    def _grouped_matrix(self, device, dtype):
        if (self.w4_decoder is not None and self.w4_decoder.e4m3.device == device
                and dtype == torch.bfloat16):
            return self.w4_decoder.matrix(self, device)
        # Each nibble expands to both a 32-bit index and a float. In
        # memory-first mode keep only one small slice beside the result.
        compact = self.low_vram and self.weight.device.type == "cpu"
        packed = None if compact else self.stored_weight(device)
        scale = self.scale.to(device)
        levels = self.levels.to(device) if self.levels is not None else None
        result = torch.empty(self.out_features, self.in_features, device=device, dtype=dtype)
        rows = max(1, (2**21 if compact else 2**23) // self.in_features)
        for start in range(0, self.out_features, rows):
            r = slice(start, start + rows)
            block = self._transfer(self.weight[r], device) if compact else packed[r]
            relative = self.relative[r].to(device)
            codes = unpack_w4(block, relative, levels) if levels is not None else unpack_w6(block, relative)
            result[r].copy_(codes.mul_(scale if scale.numel() == 1 else scale[r]))
            del block, codes
        return result

    def matrix(self, device, dtype):
        if self.low_vram and self._large_byte_weight():
            return self._stream_bytes(device, dtype)
        if self.relative is not None:
            return self._grouped_matrix(device, dtype)
        weight = self.stored_weight(device)
        if self.scale is None:
            return weight.to(dtype)
        if weight.dtype == torch.int8:
            # The FP32 scale promotes INT8 multiplication to FP32. Cast once on
            # store, without allocating an entire FP32 projection on every call.
            return self._decode_int8(weight, self.scale.to(device), torch.empty_like(weight, dtype=dtype))
        return self._decode_fp8(weight, self.scale.to(device), dtype)

    def _decode_fp8(self, weight, scale, dtype, result=None):
        # Legacy kernel/table tuples lack the device and alignment checks.
        # Keep the ordinary conversion available for these unbound states.
        if try_decode := getattr(self.fp8_decoder, "try_decode", None):
            decoded = try_decode(weight, scale, dtype, result)
            if self.training and (usage := getattr(self, "fp8_usage", None)):
                if decoded is None:
                    usage.skipped += 1
                else:
                    usage.used += 1
            if decoded is not None:
                return decoded
        # FP8 cannot use mixed-dtype multiplication. Limit scratch to 16 MiB
        # even for the largest FFN projections. Never mutate backing weights.
        if dtype == torch.float32 and result is None:
            return weight.to(dtype=torch.float32, copy=True).mul_(scale)
        if result is None:
            result = torch.empty_like(weight, dtype=dtype)
        rows = max(1, 2**22 // weight.size(1))
        for start in range(0, weight.size(0), rows):
            section = slice(start, start + rows)
            values = weight[section].to(dtype=torch.float32, copy=True)
            result[section].copy_(values.mul_(scale if scale.numel() == 1 else scale[section]))
            del values
        return result

    def forward(self, x, *, pre_rotated=False):
        if self.embedding:
            # Gather only the requested vocabulary rows before dequantization.
            rows = F.embedding(x, self.weight).float()
            scale = self.scale if self.scale.numel() == 1 else F.embedding(x, self.scale)
            return rotate_groups(rows * scale, self.rotation).to(self.compute_dtype)
        if self.grouped_plan is not None and not pre_rotated and self.training and torch.is_grad_enabled():
            out = self.grouped_plan.linear(x, self)
            if out is not None:
                return out
        if self.fp8_plan is not None and self.training and torch.is_grad_enabled():
            out = self.fp8_plan.linear(x, self)
            if out is not None:
                return out
        if self.kernels is not None and self.training and torch.is_grad_enabled():
            from .cuda_ops import Int8Product

            return Int8Product.apply(x, self)
        if self.rotation and not pre_rotated:
            if self.int8_decoder is not None or self.w4_decoder is not None:
                from .cuda_ops import rotated_input

                x = rotated_input(x, self.rotation)
            else:
                x = rotate_groups(x, self.rotation)
        return _Matmul.apply(x, self)
