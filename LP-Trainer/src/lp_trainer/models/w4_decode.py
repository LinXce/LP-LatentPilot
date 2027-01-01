"""Fused W4A8 and W6A8 decode to BF16 or the exact unscaled integer grid."""

from functools import lru_cache
from typing import NamedTuple

import torch

from ..kernels.hardware import native_bf16
from .nvrtc import compile_kernel
from .quant import FrozenProjection, unpack_w4, unpack_w6

# The relative E4M3 scale is common to 16 adjacent elements. Round to the
# prescribed signed integer grid before applying the FP32 output-channel scale.
# Using two BF16 operands here instead would alter weights at half-integers.
_OUTPUT = r"""
#if LP_INT_GRID
typedef uint2 Payload;
#else
typedef uint4 Payload;
#endif

__device__ __forceinline__ void store_pair(Payload &out, int j, float a, float b, float channel) {
#if LP_INT_GRID
    unsigned x = unsigned(int(a)) & 255u;
    unsigned y = unsigned(int(b)) & 255u;
    reinterpret_cast<unsigned short*>(&out)[j] = x | (y << 8);
#else
    unsigned result;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(b*channel), "f"(a*channel));
    reinterpret_cast<unsigned*>(&out)[j] = result;
#endif
}
"""

_SOURCE = r"""
__device__ __forceinline__ float lookup(unsigned byte, const float *bins, float relative) {
    float v = rintf(bins[byte & 15u] * relative);
    return fabsf(v) > 127.0f ? copysignf(127.0f, v) : v;
}

extern "C" __global__ void unpack_w4(
        const unsigned* __restrict__ codes, const unsigned char* __restrict__ groups,
        const float * __restrict__ scales, const float * __restrict__ bins,
        const float * __restrict__ e4m3, Payload* __restrict__ dense, int count, int pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned word = codes[i];
    float channel = scales[i / pitch];
    float relative = e4m3[groups[i >> 1]];
    Payload output;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        // Even columns are stored in the LOW nibble.
        float a = lookup(word >> (8*j), bins, relative);
        float b = lookup(word >> (8*j+4), bins, relative);
        store_pair(output, j, a, b, channel);
    }
    dense[i] = output;
}
"""


_W6_SOURCE = r"""
extern "C" __global__ void unpack_w6(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ groups,
        const float* __restrict__ scales, const float* __restrict__ e4m3,
        Payload* __restrict__ dense, int count, int pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int row = i / pitch, word = i - row * pitch;
    // Each row starts with four low bytes per word followed by two high bytes.
    const unsigned char *base = codes + row * (6 * pitch);
    unsigned lo = reinterpret_cast<const unsigned*>(base)[word];
    unsigned hi = reinterpret_cast<const unsigned short*>(base + 4 * pitch)[word];
    float channel = scales[row], relative = e4m3[groups[i >> 1]];
    Payload output;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned u = lo >> (8*j), v = hi >> (4*j);
        int a = int((u & 15) | ((v & 3) << 4)) - 32;
        int b = int(((u >> 4) & 15) | ((v & 12) << 2)) - 32;
        // Rounded zero on the signed integer grid is always positive zero.
        float x = max(-127, min(127, __float2int_rn(a * relative)));
        float y = max(-127, min(127, __float2int_rn(b * relative)));
        store_pair(output, j, x, y, channel);
    }
    dense[i] = output;
}
"""


def _supported(m):
    return (type(m) is FrozenProjection and m.relative is not None and not m.embedding
            and m.weight.dtype == torch.int8 and m.relative.dtype == torch.float8_e4m3fn
            and m.in_features % 16 == 0 and m.relative.shape == (m.out_features, m.in_features // 16)
            and ((m.levels is None and m.in_features % 32 == 0 and m.weight.size(1)*4 == m.in_features*3)
                 or (m.levels is not None and m.levels.dtype == torch.float32 and m.levels.numel() == 16))
            and m.scale is not None and m.scale.dtype == torch.float32 and m.scale.numel() == m.out_features
            and 0 < m.weight.numel() < 2**31
            and all(v.is_contiguous() and v.device.type != "meta" and not v.data_ptr() % 4
                    for v in (m.weight, m.relative, m.scale, m.levels) if v is not None))


class Decoder(NamedTuple):
    kernel: object
    e4m3: torch.Tensor
    staging: object = None
    bits: int = 4
    integer: bool = False

    def unpack(self, data, relative, scale, levels, dst):
        words = dst.numel() // 8
        args = [data, relative, scale]
        if self.bits == 4:
            args.append(levels)
        self.kernel(grid=((words + 255) // 256, 1, 1), block=(256, 1, 1),
                    args=[*args, self.e4m3, dst, words, dst.size(1) // 8])

    def matrix(self, m, device):
        # Integer output stops before channel scaling. The matrix product
        # consumes the exact same row scale, without a new weight quantizer.
        dtype = torch.int8 if self.integer else torch.bfloat16
        # A compact page is copied in slices. Never create a full-device
        # source replica on top of a large BF16 output in this mode.
        out = torch.empty((m.out_features, m.in_features), device=device, dtype=dtype)
        if (m.page is None and m.weight.device == device and m.relative.device == device
                and m.scale.device == device and (self.bits == 6 or m.levels.device == device)):
            self.unpack(m.weight, m.relative, m.scale, m.levels, out)
            return out
        compact = m.low_vram and not m.weight.is_cuda
        full = None if compact else m.stored_weight(device)
        levels = m.levels.to(device) if self.bits == 4 else None
        scale = m.scale.to(device)
        start = 0
        if (compact and self.staging and not self.staging.disabled and m.page is None
                and m.relative.device.type == "cpu"):
            count = self.staging.size // (m.weight.size(1) + m.relative.size(1))
            while count and start < m.out_features:
                sl = slice(start, start + count)
                payload = self.staging.upload(m.weight[sl], m.relative[sl], device)
                if payload is None:
                    break
                self.unpack(*payload, scale[sl], levels, out[sl])
                del payload
                start += count
        count = max(1, 2**21 // m.in_features) if compact else m.out_features
        for start in range(start, m.out_features, count):
            sl = slice(start, start + count)
            data = m._transfer(m.weight[sl], device) if compact else full[sl]
            groups = m.relative[sl].to(device)
            self.unpack(data, groups, scale[sl], levels, out[sl])
            del data, groups
        return out


@lru_cache(maxsize=16)
def program(device, bits=4, integer=False):
    """Check nibble order, every finite scale, ties, saturation and signed zero once."""
    with torch.cuda.device(device), torch.no_grad():
        indices = torch.arange(256, device=device, dtype=torch.uint8)
        table = indices.view(torch.float8_e4m3fn).float()
        if bits not in (4, 6):
            raise ValueError("unsupported grouped format")
        source = _SOURCE if bits == 4 else _W6_SOURCE
        source = f"#define LP_INT_GRID {int(integer)}\n" + _OUTPUT + source
        decode = Decoder(compile_kernel(source, f"unpack_w{bits}"), table, bits=bits, integer=integer)
        # 254 rows, one per finite signed E4M3 value.
        scale_ids = indices[(indices & 127) != 127]
        packed = indices.repeat(len(scale_ids), 1).view(torch.int8)
        relative = scale_ids[:, None].repeat(1, 32).view(torch.float8_e4m3fn)
        bins = (indices[:16].float() - 7.5) * .5
        scale = (scale_ids.float() + 1)[:, None] * .0001271
        if bits == 6:
            bins = None
            # Each row contains eight copies of all 64 codes. Vary both planes.
            codes = (indices.repeat(2) * 21 + 5) & 63
            low = (codes[::2] & 15) | (codes[1::2] << 4)
            high = codes.reshape(-1, 4) >> 4
            plane = high[:, 0] | (high[:, 1] << 2) | (high[:, 2] << 4) | (high[:, 3] << 6)
            packed = torch.cat((low, plane)).repeat(len(scale_ids), 1).view(torch.int8)
            values = unpack_w6(packed, relative)
        else:
            values = unpack_w4(packed, relative, bins)
        expected = values.to(torch.int8) if integer else (values * scale).bfloat16()
        actual = torch.empty_like(expected)
        decode.unpack(packed, relative, scale, bins, actual)
        if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
            raise ValueError(f"W{bits}A8 分组解码校验失败")
        return decode


def enable(model, device, runtime, emit, *, scope):
    """Enable only on an accelerated CUDA path. Keep unsupported layouts portable."""
    if (device.type != "cuda" or torch.version.hip or runtime.get("compute_mode") not in ("fast_bf16", "fast_int8")
            or runtime.get("kernel_mode") == "legacy"):
        return 0
    formats = {4: [], 6: []}
    for layer in model.modules():
        if _supported(layer):
            formats[4 if layer.levels is not None else 6].append(layer)
    if not any(formats.values()):
        return 0
    decoders = {}
    for bits, layers in formats.items():
        if not layers:
            continue
        try:
            if not native_bf16(torch.cuda.get_device_capability(device)):
                return 0
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            decoders[bits] = program(device) if bits == 4 else program(device, bits)
        except torch.cuda.OutOfMemoryError:
            raise
        except (ImportError, RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
            emit("warning", message=f"W{bits}A8 快速解码不可用（{type(exc).__name__}），使用分片解码")
    staging = None
    if decoders and scope == "text_encoder" and runtime.get("low_vram"):
        from .w4_transfer import prepare

        # Both formats in a mixed text encoder share one pair of host slots.
        staging = prepare([m for bits in decoders for m in formats[bits]], device, runtime)
    label = "文本编码器" if scope == "text_encoder" else "底模主干"
    tile = staging.size if staging else 0
    for bits, decoder in decoders.items():
        decoder = decoder._replace(staging=staging)
        layers = formats[bits]
        for layer in layers:
            layer.w4_decoder = decoder
        emit(f"w{bits}a8_decode", component=scope, projections=len(layers), tile_bytes=tile, pinned_bytes=2*tile,
             message=f"{label} · {len(layers)} 个投影可用融合解码")
        tile = 0
    return sum(len(formats[bits]) for bits in decoders)
