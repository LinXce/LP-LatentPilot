"""Pack eligible floating projections at load time without a second checkpoint."""

import torch

from ..files import UserError
from .nvfp4_headers import aligned
from .nvfp4_pack import encode, global_scale
from .nvfp4_storage import PackedProjection

_ELEMENTS = 2**21


def _chunks(weight):
    return weight.split(max(1, _ELEMENTS // weight.size(1)))


def factor_for(key, weight):
    if (weight.device.type != "cpu" or weight.ndim != 2 or weight.requires_grad
            or weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)):
        raise UserError(f"NVFP4 仅能在加载时量化浮点主干投影 {key}")
    aligned(key, *weight.shape)
    return global_scale(_chunks(weight), key)


def _portable(weight, factor):
    rows, width = weight.shape
    codes = torch.empty((rows, width // 2), dtype=torch.uint8, device="cpu")
    scales = torch.empty((rows, width // 16), dtype=torch.float8_e4m3fn, device="cpu")
    start = 0
    for chunk in _chunks(weight):
        stop = start + chunk.size(0)
        data, groups = encode(chunk, factor)
        codes[start:stop].copy_(data)
        scales[start:stop].copy_(groups)
        start = stop
    return codes, scales


def _matches(kernel, dtype, device):
    """CPU and CUDA must agree at exponent boundaries, negative zero and underflow."""
    from .load_compression import _encode, _outputs

    # Peak 2688 means a global factor of 1.0. Groups with peak six
    # then place all values directly at the E2M1 rounding boundaries.
    ties = [6., .25, .75, 1.25, 1.75, 2.5, 3.5, 5.]
    data = torch.arange(129 * 256, dtype=torch.float32, device="cpu").view(129, 256)
    data = ((data.remainder(997) - 498) * .03125).to(dtype)
    data[0].zero_()
    data[1, 0] = 2688
    data[2, :16] = torch.tensor(ties + [-v for v in ties], device="cpu", dtype=dtype)
    data[3, :2] = torch.tensor([0., -0.], device="cpu", dtype=dtype)
    data[4].mul_(1.e-5)
    for sample in (data, data[2:]):
        factor = global_scale([sample], "probe")
        reference, steps = encode(sample, factor)
        src = sample.to(device)
        codes, scales = _outputs(src, "nvfp4", device)
        _encode(kernel, src, codes, scales, factor.item())
        if not (torch.equal(codes.cpu(), reference)
                and torch.equal(scales.view(torch.uint8).cpu(), steps.view(torch.uint8))):
            return False
    return True


def program(device, dtype, capability):
    from ..kernels.hardware import nvfp4_forward
    from .nvfp4_load_source import source
    from .nvrtc import compile_kernel

    native = nvfp4_forward(capability)
    kernel = compile_kernel(source(dtype == torch.bfloat16, dtype == torch.float32, native),
                            "lp_nv4_pack", arch_specific=native)
    return (kernel, "") if _matches(kernel, dtype, device) else (None, "rounding")


def load_projection(key, weight, where, dtype, *, factor=None, encoder=None):
    """Use the disk encoder's rounding and scale, including one factor per fused QKV."""
    if factor is None:
        factor = factor_for(key, weight)
    result = None
    if encoder is not None and encoder.fused:
        if encoder.page_scratch:
            try:
                result = encoder.try_encode(weight, host=torch.device(where).type == "cpu", factor=factor.item())
            except torch.cuda.OutOfMemoryError:
                encoder.page_scratch = False
                encoder.skip("memory")
        else:
            encoder.skip("memory")
    codes, scales = result if result is not None else _portable(weight, factor)
    return PackedProjection(codes, block_scale=scales, tensor_scale=factor, dtype=dtype, logical=True).to(where)
