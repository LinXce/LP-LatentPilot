"""ConvRot and optional INT8 tensor operations, independent of model and kernel discovery."""

from functools import lru_cache

import torch

from .formats import CONVROT_WIDTHS

_MAX_ELEMENTS = 2**31 - 1


@lru_cache(maxsize=32)
def rotation_matrix(size, device, dtype):
    # ConvRot uses a normalized, symmetric base-four Hadamard transform.
    # The matrix is its own inverse. Build it only once for each compute type.
    with torch.inference_mode(False):
        h4 = torch.full((4, 4), 0.5)
        h4[torch.arange(4), torch.arange(3, -1, -1)] = -0.5
        result = h4
        while result.shape[0] < size:
            result = torch.kron(result, h4)
        return result.to(device=device, dtype=dtype)


def rotate_groups(x, size):
    if not size:
        return x
    return (x.reshape(-1, size) @ rotation_matrix(size, x.device, x.dtype)).reshape_as(x)


def encode(x, kernels):
    """Return None when alignment or layout requires the regular rotation."""
    if (not kernels or "convrot_encode" not in kernels or not x.is_cuda or x.dtype != torch.bfloat16
            or not x.ndim or x.shape[-1] not in CONVROT_WIDTHS or not 0 < x.numel() <= _MAX_ELEMENTS
            or not x.is_contiguous() or x.data_ptr() % 16):
        return None
    width = x.shape[-1]
    rows = x.numel() // width
    codes = x.new_empty((rows, width), dtype=torch.int8)
    steps = x.new_empty((rows, 1), dtype=torch.float32)
    if kernels.get("convrot_impl") == "mma":
        kernels["convrot_encode"](x, steps, codes)
    else:
        kernels["convrot_encode"](grid=(rows, 1, 1), block=(width // 16, 1, 1), args=[x, codes, steps])
    return codes, steps


def has_inverse(kernels, width, rotation):
    return rotation == 256 and width in CONVROT_WIDTHS and bool(kernels) and "convrot_backward" in kernels


def decode(accum, steps, scale, backward, kernels, rotation, *, out=None):
    """Try to fuse inverse rotation for dX or use vector loads for plain outputs."""
    if (not kernels or not accum.is_cuda or accum.dtype != torch.int32 or accum.ndim != 2
            or not 0 < accum.numel() <= _MAX_ELEMENTS or not accum.is_contiguous()
            or accum.data_ptr() % 16 or accum.shape[0] > 65535):
        return None
    rows, width = accum.shape
    if (steps.dtype != torch.float32 or steps.device != accum.device
            or steps.numel() != rows or not steps.is_contiguous()):
        return None
    if out is not None and (out.device != accum.device or out.dtype != torch.bfloat16 or out.shape != accum.shape
                            or not out.is_contiguous() or out.data_ptr() % (16 if rotation else 8)):
        return None
    if rotation:
        if not backward or not has_inverse(kernels, width, rotation):
            return None
        if out is None:
            out = torch.empty_like(accum, dtype=torch.bfloat16)
        if kernels.get("convrot_impl") == "mma":
            kernels["convrot_backward"](accum, steps, out)
        else:
            kernels["convrot_backward"](grid=((width + 4095) // 4096, rows, 1), block=(256, 1, 1),
                                        args=[accum, steps, out, width])
        return out
    if ("decode4" not in kernels or width < 2048 or width % 4 or scale.device != accum.device
            or scale.dtype != torch.float32 or not scale.is_contiguous()
            or (not backward and (scale.numel() not in (1, width) or scale.data_ptr() % 16))):
        if usage := kernels.get("decode_usage"):
            usage.skipped += 1
        return None
    if out is None:
        out = torch.empty_like(accum, dtype=torch.bfloat16)
    columns = width // 4
    kernels["decode4"](grid=((columns + 127) // 128, rows, 1), block=(128, 1, 1),
                       args=[accum, steps, scale, 0 if backward else scale.numel(), out, columns])
    if usage := kernels.get("decode_usage"):
        usage.used += 1
    return out
