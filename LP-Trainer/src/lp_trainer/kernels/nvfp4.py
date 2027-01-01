"""Opt-in MOSS input gradients via native block-scaled NVFP4 GEMMs.

Forward and LoRA/LoKr gradients keep their established paths. Transform a
single frozen INT8 weight directly into the layout needed by dY @ W. Neither
a dense weight nor a second persistent copy of the model is required.
"""

from functools import lru_cache

import torch
from torch.nn import functional as F

from ..files import UserError
from ..models.nvrtc import compile_kernel
from .validation import Dispatch

_MAX = 2**31 - 1
_PROBE_ERRORS = (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError)


def _alpha(peak):
    # One FP32 scalar per operand. Keep it on the compute stream, including
    # for an all-zero operand. NaN/Inf must propagate to the existing guards.
    return peak.float().clamp_min_(1.e-30).div_(448. * 6.)


def _gradient(x, kernels):
    peak, pack = kernels
    rows, width = x.shape
    scale = x.new_zeros((), dtype=torch.float32)
    count = x.numel() // 8
    blocks = (count + 255) // 256
    peak(grid=(min(blocks, 2048), 1, 1), block=(256, 1, 1), args=[x, scale, count])
    data = x.new_empty((rows, width // 2), dtype=torch.uint8)
    # Only the swizzled scale buffer requires 128-row alignment. Do not
    # pad the GEMM or discard a partial sequence, e.g. 4097 real rows.
    scales = data.new_empty(((rows + 127) // 128 * 128 * (width // 16),))
    if rows % 128:
        scales[-128 * (width // 16):].zero_()
    pack(grid=(blocks, 1, 1), block=(256, 1, 1),
         args=[x, data, scales, scale, width // 16, count])
    return data, scales, scale


def _weight(w, row, scale, kernel):
    n, k = w.shape
    data = w.new_empty((k, n // 2), dtype=torch.uint8)
    scales = data.new_empty((n * k // 16,))
    kernel(grid=(k // 128, n // 128, 1), block=(256, 1, 1),
           args=[w, row, data, scales, scale, n, k, int(row.numel() != 1)])
    return data, scales, scale


def _multiply(left, right):
    x, sx, ax = left
    w, sw, aw = right
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    swizzle = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    return F.scaled_mm(
        x.view(torch.float4_e2m1fn_x2), w.view(torch.float4_e2m1fn_x2).T,
        [sx.view(torch.float8_e4m3fn), ax], recipe, [sw.view(torch.float8_e4m3fn), aw], recipe,
        swizzle, swizzle, output_dtype=torch.bfloat16,
    )


def _probe(device, gradient, weight):
    # Exact integer patterns exercise scale swizzling across the 128-row
    # boundary, both nibbles, the transpose and both tensor multipliers.
    # Keep gradients and weights out of the user's RNG stream.
    i = torch.arange(129, device=device)[:, None]
    j = torch.arange(256, device=device)
    values = torch.where(j % 2 == 0, 3, -6)
    x = (values * (1 << ((i + j // 16) % 4))).bfloat16()
    w = (values[:, None] * (1 << ((j[:, None] // 16 + j) % 3))).to(torch.int8)
    row = (1 << (j // 16 % 3)).float().view(-1, 1) / 32
    a = _gradient(x, gradient)
    # A binary scale makes every block in the probe exactly representable.
    b = _weight(w, row, torch.tensor(1 / 256., device=device), weight)
    result = _multiply(a, b)
    reference = (x.float() @ (w * row)).bfloat16()
    if not torch.equal(result, reference):
        raise RuntimeError("NVFP4 本机数值校验不通过")


@lru_cache(maxsize=8)
def _compile(device):
    from ..models import convrot_mma
    from . import nvfp4_source

    with torch.cuda.device(device), torch.no_grad():
        gradient = (
            compile_kernel(nvfp4_source.PEAK, "lp_fp4_peak"),
            compile_kernel(nvfp4_source.GRADIENT, "lp_fp4_gradient", arch_specific=True),
        )
        weight = compile_kernel(nvfp4_source.WEIGHT, "lp_fp4_weight", arch_specific=True)
        _probe(device, gradient, weight)
        inverse = convrot_mma.build(True, inplace=True)
    return gradient, weight, inverse


def _supported(layer):
    n, k = layer.out_features, layer.in_features
    return (layer.weight.dtype == torch.int8 and layer.weight.shape == (n, k)
            and not layer.embedding and layer.relative is None and layer.weight.is_contiguous()
            and layer.scale is not None and layer.scale.shape in ((1, 1), (n, 1))
            and layer.scale.dtype == torch.float32 and layer.rotation in (0, 256)
            and n % 128 == k % 128 == 0 and 0 < n * k <= _MAX
            and (not layer.rotation or k in (3072, 8192)))


class Plan:
    def __init__(self, device, kernels):
        self.device = device
        self.gradient, self.weight, self.inverse = kernels
        self.dispatch = Dispatch()

    def bind(self, model):
        from ..models.quant import FrozenProjection

        count = 0
        for block in model.layers:
            for layer in block.proj.modules():
                if type(layer) is FrozenProjection and _supported(layer):
                    # INT8 code magnitude is bounded by 128. Its per-channel
                    # scales are frozen. One scalar per layer survives a step.
                    layer.nvfp4_alpha = _alpha(layer.scale.to(self.device).abs().amax() * 128)
                    layer.nvfp4_plan = self
                    count += 1
        if not count:
            raise UserError("NVFP4 反向没有可用的 MOSS INT8 投影，请关闭此选项")
        return count

    def input_gradient(self, grad, layer, *, lora=None):
        n, k = layer.out_features, layer.in_features
        if (not layer.training or torch.are_deterministic_algorithms_enabled()
                or grad.device != self.device or grad.dtype != torch.bfloat16 or not grad.ndim
                or grad.size(-1) != n or not 0 < grad.numel() <= _MAX):
            return self.dispatch.skip("layout")
        rows = grad.numel() // n
        if rows < 128 or rows * k > _MAX:
            return self.dispatch.skip("rows")
        values = grad.reshape(rows, n).contiguous()
        if values.data_ptr() % 16:
            values = values.clone()
        # The paging window grants the same read-only view used by INT8.
        # Do not request the weight twice or store its address in autograd.
        raw = layer.stored_weight(grad.device)
        if raw.data_ptr() % 4:
            raw = raw.contiguous().clone()
        row = layer.scale.to(grad.device).contiguous()
        operands = _gradient(values, self.gradient)
        packed = _weight(raw, row, layer.nvfp4_alpha, self.weight)
        out = _multiply(operands, packed)
        del packed, operands, raw, values  # Release scratch before the optional inverse/LoRA probe.
        if layer.rotation and lora is not None and layer.lora_grad.add_rotated(out, lora, self.inverse):
            lora = None  # The two rounded contributions are already in out.
        elif layer.rotation:
            # This variant consumes BF16 in-place. Its scale pointer is unused.
            self.inverse(out, layer.nvfp4_alpha, out)
        if lora is not None:
            layer.lora_grad.add_input(out, lora)
        self.dispatch.counts["used"] += 1
        self.dispatch.seen[(n, k, row.numel(), layer.rotation)] = "used"
        return out.view(*grad.shape[:-1], k)

    def summary(self):
        return self.dispatch.summary()


def build(device):
    """Fail before training if an explicitly requested numerical mode is unavailable."""
    from .hardware import nvfp4_backward

    if device.type != "cuda" or torch.version.hip or not nvfp4_backward(torch.cuda.get_device_capability(device)):
        raise UserError("NVFP4 反向需要支持原生四位计算的 NVIDIA Blackwell 显卡，请关闭 NVFP4 反向")
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    if not callable(getattr(F, "scaled_mm", None)):
        raise UserError("当前 PyTorch 没有 scaled_mm，请关闭 NVFP4 反向或安装支持 NVFP4 的 CUDA 版本")
    try:
        return Plan(device, _compile(device))
    except torch.cuda.OutOfMemoryError:
        raise
    except _PROBE_ERRORS as exc:
        raise UserError(f"本机 NVFP4 算子编译或数值校验失败（{type(exc).__name__}），"
                        "请关闭 NVFP4 反向，检查 PyTorch、CUDA 和驱动版本") from exc
