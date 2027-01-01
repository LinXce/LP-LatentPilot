"""Optional bounded GPU packer for loading floating DiT projections.

This code does not run in training steps. Compressed inputs bypass the packer.
"""

from collections import Counter
from functools import lru_cache

import torch

from ..kernels.hardware import native_bf16
from .nvrtc import compile_kernel
from .pack_source import ROW_WIDTHS, source

_DTYPES = {"int8": torch.int8, "fp8": torch.float8_e4m3fn}
_CHUNK = 2**22  # <= 8 MiB half-width input per host transfer.


def _outputs(weight, mode, device):
    rows, width = weight.shape
    if mode == "nvfp4":
        return (torch.empty((rows, width // 2), dtype=torch.uint8, device=device),
                torch.empty((rows, width // 16), dtype=torch.float8_e4m3fn, device=device))
    return (torch.empty((rows, width), dtype=_DTYPES[mode], device=device),
            torch.empty((rows, 1), dtype=torch.float32, device=device))


def _encode(kernel, weight, codes, scales, factor=None):
    if factor is not None:
        vectors = weight.numel() // 8
        kernel(grid=((vectors + 255) // 256, 1, 1), block=(256, 1, 1),
               args=[weight, codes, scales, float(factor), vectors])
        return
    kernel(grid=(weight.shape[0], 1, 1), block=(256, 1, 1),
           args=[weight, codes, scales, weight.shape[1]])


def _matches(kernel, dtype, mode, device):
    """Check local rounding once without consuming the training RNG."""
    from .quant import compress

    col = torch.arange(1024, device=device, dtype=torch.float32)
    row = torch.arange(129, device=device, dtype=torch.float32)
    data = ((col[None, :] - 512) * row[:, None] * .000317).to(dtype)
    data[1].mul_(1e-12)
    data[2, :4] = torch.tensor([0., .5, 1.5, -2.5], dtype=dtype, device=device)
    expected, steps = compress(data, mode)
    codes, scales = _outputs(data, mode, device)
    _encode(kernel, data, codes, scales)
    return torch.equal(steps, scales) and torch.equal(expected.view(torch.uint8), codes.view(torch.uint8))


@lru_cache(maxsize=16)
def _program(device, dtype, mode):
    capability = torch.cuda.get_device_capability(device)
    if (torch.version.hip or not native_bf16(capability)
            or (mode in ("fp8", "nvfp4") and capability < (8, 9)) or not hasattr(torch.cuda, "_compile_kernel")):
        return None, "hardware"
    try:
        with torch.cuda.device(device):
            if mode == "nvfp4":
                from .nvfp4_load import program

                return program(device, dtype, capability)
            kernel = compile_kernel(source(dtype == torch.bfloat16, mode == "fp8"), "pack_rows")
            if not _matches(kernel, dtype, mode, device):
                return None, "rounding"
            return kernel, ""
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        return None, "compiler"


def _convert(kernel, weight, mode, device, host, uploads, factor=None):
    codes, scales = _outputs(weight, mode, "cpu" if host else device)
    if weight.is_cuda and not host:
        _encode(kernel, weight, codes, scales, factor)
        return codes, scales
    # Stream the *source* even if all codes stay on the GPU. This avoids
    # materializing a full BF16/FP16 weight immediately before compressing it.
    rows = max(1, 2 * _CHUNK // weight.element_size() // weight.size(1))
    for first in range(0, weight.size(0), rows):
        part = slice(first, first + rows)
        chunk = (uploads.resolve(None, 0, weight[part], device) if uploads is not None
                 else weight[part].to(device, non_blocking=True))
        if host:
            q, s = _outputs(chunk, mode, device)
            _encode(kernel, chunk, q, s, factor)
            codes[part].copy_(q)
            scales[part].copy_(s)
            del q, s
        else:
            _encode(kernel, chunk, codes[part], scales[part], factor)
        del chunk
    return codes, scales


class LoadEncoder:
    """One report per load, no synchronization or counter updates during training."""

    def __init__(self, device, mode, *, fused=True, prepare=True):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.mode = mode
        self.fused = fused
        self.prepare = prepare
        self.prepared = 0
        self.page_scratch = True
        self.uploads = None
        self.tried_pinning = False
        self.misses = Counter()
        self.used = self.values = self.paged = 0

    def skip(self, reason):
        self.misses[reason] += 1

    def _buffers(self, weight):
        if weight.is_cuda or weight.is_pinned():
            return None
        if not self.tried_pinning:
            from .paging import _TransferBuffers, available_host_bytes

            self.tried_pinning = True
            if available_host_bytes() >= 2 * 2**30:
                try:
                    self.uploads = _TransferBuffers(2 * _CHUNK, 2)
                except (MemoryError, RuntimeError):
                    # Pinned memory is optional. Page-aligned mmap still works.
                    pass
        return self.uploads

    def try_encode(self, weight, *, host, factor=None):
        four = self.mode == "nvfp4"
        if (self.device.type != "cuda" or four != (factor is not None)
                or (weight.device.type != "cpu" and weight.device != self.device)
                or weight.ndim != 2 or not weight.is_contiguous()
                or not 0 < weight.numel() < 2**31 or weight.requires_grad
                or (weight.is_cuda and weight.data_ptr() % (16 if four else 8))):
            return self.skip("layout")
        if four:
            if (weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                    or weight.size(1) % 64 or weight.size(0) % 128
                    or weight.size(1) * weight.element_size() > 2 * _CHUNK):
                return self.skip("layout")
        elif (self.mode not in _DTYPES or weight.dtype not in (torch.float16, torch.bfloat16)
              or weight.size(1) not in ROW_WIDTHS):
            return self.skip("layout")
        fn, why = _program(self.device, weight.dtype, self.mode)
        if fn is None:
            return self.skip(why)
        # Transfer-buffer events must use the current stream of *this* GPU.
        with torch.cuda.device(self.device):
            result = _convert(fn, weight, self.mode, self.device, host, self._buffers(weight), factor)
        self.used += 1
        self.values += weight.numel()
        self.paged += int(host)
        return result

    def convert(self, weight, destination, *, paged):
        """Use the old compression path when unsupported. Stop trying scratch after one OOM."""
        from .quant import compress

        if self.fused:
            if not paged or self.page_scratch:
                try:
                    result = self.try_encode(weight, host=torch.device(destination).type == "cpu")
                    if result is not None:
                        return result
                except torch.cuda.OutOfMemoryError:
                    if not paged:
                        raise
                    self.page_scratch = False
                    self.skip("memory")
            else:
                self.skip("memory")
        if paged and self.page_scratch:
            try:
                return compress(weight, self.mode, scratch_device=self.device)
            except torch.cuda.OutOfMemoryError:
                self.page_scratch = False
        return compress(weight.to(destination), self.mode)

    def report(self, emit, *, load_seconds=None):
        if self.used or self.misses:
            total = self.used + sum(self.misses.values())
            labels = {"layout": "输入布局", "hardware": "硬件条件", "compiler": "编译环境",
                      "rounding": "舍入校验", "memory": "暂存空间"}
            reason = "、".join(f"{labels.get(k, k)} {n}" for k, n in self.misses.items())
            emit("base_quantization", format=self.mode, projections=total, fused=self.used, prepared=self.prepared,
                 elements=self.values, paged=self.paged, fallback=dict(self.misses),
                 **({"load_seconds": round(load_seconds, 4)} if load_seconds is not None else {}),
                 pinned_bytes=4 * _CHUNK if self.uploads is not None else 0,
                 message=f"{self.mode.upper()} 融合量化 {self.used}/{total} 个投影"
                         + (f" · 并行准备比例 {self.prepared} 个" if self.prepared else "")
                         + (f" · 已回退（{reason}）" if reason else ""))
