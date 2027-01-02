"""Fuse the already validated LoRA input-gradient edge at its original BF16 rounding point."""
from functools import lru_cache

import torch

from ..models.nvrtc import compile_kernel
from . import byte_gemm, convrot_grad, lora_grad
from .validation import Dispatch


def worthwhile(rows, inner, cols, rank, narrow, rotation):
    """SM120. Large ranks or long K reductions can erase the saved read/write."""
    if rows < 2048:
        return False
    if rotation == "mma":
        return cols in (3072, 8192) and rank in (16, 32, 64)
    if rotation == "butterfly":
        if cols == 3072:
            return rank == 16
        return cols == 8192 and (rank in (16, 32) or (rank == 64 and rows >= 3072))
    if rotation or rank not in (16, 32) or inner not in (2048, 3072, 6144):
        return False
    if cols == 8192:
        return rows >= (3072 if narrow else 2048)
    return cols == inner


@lru_cache(maxsize=12)
def _compile(device, rank, narrow):
    from .gemm_source import SOURCE

    header = f"#define LP_DIRECT 1\n#define RANK {rank}\n#define LP_LORA_K8 {int(narrow)}\n"
    with torch.cuda.device(device):
        return compile_kernel(header + SOURCE, "lp_int8_gemm")


@torch.no_grad()
def _matches(kernel, core, add, parts, rank):
    """Test nonzero LoRA contributions even if the current up projection is all zero."""
    codes, weight, steps, scale = parts
    device, cols = codes.device, weight.size(1)
    rng = torch.Generator(device=device).manual_seed(8102)
    rows = min(129, codes.size(0))
    low = torch.randn(rows, rank, device=device, dtype=torch.bfloat16, generator=rng)
    down = torch.randn(rank, cols, device=device, dtype=torch.float32, generator=rng)
    ref = torch.empty(rows, cols, device=device, dtype=torch.bfloat16)
    trial = torch.empty_like(ref)
    byte_gemm.launch(core, codes[:rows], weight, steps, scale, ref, True, group=1)
    lora_grad._launch(add, low, down, ref)
    byte_gemm.launch(kernel, codes[:rows], weight, steps, scale, trial, True, low, down, group=1)
    return torch.equal(trial, ref)


class Plan:
    """Attempt one edge. On rejection the caller still owns the entire two-stage operation."""
    def __init__(self):
        self.dispatch = Dispatch()
        self.compiled = {}
        self.inverses = {}

    def _eligible(self, inner, out, adapter, prepared, variant):
        low, down, add = prepared
        if add is None:
            return self.dispatch.skip("gradient_unavailable")
        rows, cols = out.shape
        rank = down.size(0)
        narrow = add is adapter.alternate.get(rank)
        if not worthwhile(rows, inner, cols, rank, narrow, variant):
            return self.dispatch.skip("shape_policy")
        if (low.shape != (rows, rank) or down.shape != (rank, cols) or low.dtype != torch.bfloat16
                or down.dtype != torch.float32 or not low.is_contiguous() or not down.is_contiguous()
                or low.data_ptr() % 4 or down.data_ptr() % 4 or not low.device == down.device == out.device):
            return self.dispatch.skip("layout")
        return True

    def rotated_tail(self, out, adapter, prepared, variant, inverse, *, streamed_inner=None):
        """Call once for the whole output, regardless of how dY was encoded."""
        if streamed_inner is not None and not self._eligible(streamed_inner, out, adapter, prepared, variant):
            return False
        low, down, add = prepared
        narrow = add is adapter.alternate.get(down.size(0))
        if variant not in self.inverses:
            self.inverses[variant] = convrot_grad.Plan(butterfly=variant == "butterfly")
        if not self.inverses[variant].apply(out, low, down, narrow, inverse, add):
            return False
        adapter.narrow_calls += int(narrow)
        return True

    def apply(self, parts, out, adapter, prepared, core, variant, inverse, group=None):
        if prepared[2] is None:
            return self.dispatch.skip("gradient_unavailable")
        codes, weight, steps, scale = parts
        if not self._eligible(codes.size(1), out, adapter, prepared, variant):
            return False
        low, down, add = prepared
        rows, cols = out.shape
        rank = down.size(0)
        narrow = add is adapter.alternate.get(rank)
        if variant:
            # First combine the byte tiles. Only the inverse and add share a launch.
            byte_gemm.launch(core, codes, weight, steps, scale, out, True, group=group or byte_gemm.direct_group(rows))
            if not self.rotated_tail(out, adapter, prepared, variant, inverse):
                inverse(out, steps, out)
                adapter.add_input(out, prepared)
            return True
        else:
            key = (rank, narrow)
            if key not in self.compiled:
                try:
                    self.compiled[key] = _compile(out.device, rank, narrow)
                except torch.cuda.OutOfMemoryError:
                    raise
                except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
                    self.compiled[key] = None
            kernel = self.compiled[key]
            if not kernel:
                return self.dispatch.skip("compiler")
            if not self.dispatch.accept((codes.size(1), cols, rank, narrow),
                                        lambda: _matches(kernel, core, add, parts, rank)):
                return False
            byte_gemm.launch(kernel, codes, weight, steps, scale, out, True, low, down,
                             group=group or byte_gemm.direct_group(rows))
        adapter.narrow_calls += int(narrow)
        return True

    def summary(self):
        counts = self.dispatch.counts.copy()
        rotated = 0
        for plan in self.inverses.values():
            counts.update(plan.dispatch.counts)
            rotated += plan.dispatch.counts["used"]
        if counts:
            return dict(used=counts["used"], calls=sum(counts.values()), rotated=rotated,
                        fallbacks={k: n for k, n in counts.items() if k != "used"})
