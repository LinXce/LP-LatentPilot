"""Run-local eligibility for an exact ConvRot inverse plus BF16 LoRA dX."""
from functools import lru_cache

import torch

from ..models.nvrtc import compile_kernel
from .validation import Dispatch

_ROWS = 32  # 16 KiB of dX plus up to 32 KiB for the cast parameter.


@lru_cache(maxsize=24)
def _compile(device, rank, narrow, butterfly=False):
    from .convrot_grad_source import DX

    defines = f"#define RANK {rank}\n#define TILE_ROWS {_ROWS}\n#define NARROW {int(narrow)}\n"
    defines += f"#define LP_BUTTERFLY {int(butterfly)}\n"
    with torch.cuda.device(device):
        return compile_kernel(defines + DX, "lp_convrot_lora_dx")


def _launch(kernel, low, weight, out):
    rows, width = out.shape
    kernel(grid=(width // 256, (rows + _ROWS - 1) // _ROWS, 1), block=(_ROWS * 4, 1, 1),
           args=[low, weight, out, rows, width])


@torch.no_grad()
def _matches(device, width, rank, kernel, inverse, add):
    """Probe the exact two kernels being replaced, including their BF16 rounding."""
    from . import lora_grad

    rng = torch.Generator(device=device).manual_seed(5102)
    opts = dict(device=device, generator=rng)
    low = torch.randn(129, rank, dtype=torch.bfloat16, **opts)
    weight = torch.randn(rank, width, dtype=torch.float32, **opts)
    src = torch.randn(129, width, dtype=torch.bfloat16, **opts)
    ref = src.clone()
    inverse(ref, weight, ref)  # The in-place BF16 inverse ignores steps.
    lora_grad._launch(add, low, weight, ref)
    _launch(kernel, low, weight, src)
    return torch.equal(ref, src)


class Plan:
    def __init__(self, *, butterfly=False):
        self.butterfly = butterfly
        self.kernels = {}
        self.dispatch = Dispatch()

    def apply(self, out, low, weight, narrow, inverse, add):
        rows, width = out.shape
        rank = low.size(1)
        # Called after the standalone LoRA probe, and only on a private dX
        # allocated by the frozen projection. Never retain a paging view.
        if (not out.is_cuda or not out.is_contiguous() or out.dtype != torch.bfloat16
                or out.device != low.device or out.data_ptr() % 16 or width not in (3072, 8192)
                or low.dtype != torch.bfloat16 or not low.is_contiguous() or low.data_ptr() % 4
                or weight.device != out.device or weight.dtype != torch.float32 or not weight.is_contiguous()
                or not 128 <= rows <= 65535 or rank not in (16, 32, 64)
                or low.shape != (rows, rank) or weight.shape != (rank, width)):
            return self.dispatch.skip("layout")
        key = rank, narrow
        if key not in self.kernels:
            try:
                self.kernels[key] = _compile(out.device, rank, narrow, self.butterfly)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
                self.kernels[key] = None
        kernel = self.kernels[key]
        if kernel is None:
            return self.dispatch.skip("compiler")
        if not self.dispatch.accept((width, rank, narrow),
                                    lambda: _matches(out.device, width, rank, kernel, inverse, add)):
            return False
        _launch(kernel, low, weight, out)
        return True
