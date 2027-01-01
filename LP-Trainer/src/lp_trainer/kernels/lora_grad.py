"""Fuse LoRA dX into the private BF16 input gradient of the frozen projection.

The lower parameter still uses the original linear backward (including its
checkpoint). Its input was detached only for this path. Hence even a rejected
kernel must add that edge exactly once.
"""
from functools import lru_cache

import torch

from ..models.nvrtc import compile_kernel
from .validation import Dispatch


@lru_cache(maxsize=12)
def _compile(device, rank, narrow=False):
    from .grad_source import DX

    with torch.cuda.device(device):
        return compile_kernel(f"#define RANK {rank}\n#define LP_LORA_K8 {int(narrow)}\n" + DX, "lp_lora_dx")


def _launch(kernel, grad, weight, out):
    rows, cols = out.shape
    kernel(grid=(cols // 128, (rows + 127) // 128, 1), block=(128, 1, 1),
           args=[grad, weight, out, rows, cols])


def _matches(kernel, rows, weight):
    """Probe the local BLAS at the actual shape, using only one large scratch tensor."""
    rng = torch.Generator(device=weight.device).manual_seed(171)
    rank, width = weight.shape
    opts = dict(device=weight.device, dtype=torch.bfloat16, generator=rng)
    grad = torch.randn(rows, rank, **opts)
    # Exercise non-zero gradients even at the first LoRA update.
    delta = grad @ weight.bfloat16()
    sample = torch.zeros_like(delta[:129])
    ref = sample + delta[:sample.size(0)]
    _launch(kernel, grad, weight, sample)
    return torch.equal(sample, ref)


class Plan:
    def __init__(self, kernels):
        self.kernels = kernels
        self.dispatch = Dispatch()
        self.alternate = {}
        self.narrow_shapes = set()
        self.narrow_calls = 0
        self.convrot = None

    def _select(self, key, kernel, weight):
        rows, width, rank = key
        if _matches(kernel, rows, weight):
            return True
        # BLAS can also select K8 on 3072/4096/6144 columns for long
        # sequences. Require the same full-shape probe as for wide FFNs.
        if not weight.is_cuda or rows < 2048 or width < 3072:
            return False
        if rank not in self.alternate:
            try:
                self.alternate[rank] = _compile(weight.device, rank, True)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
                self.alternate[rank] = None
        other = self.alternate[rank]
        if other and _matches(other, rows, weight):
            self.narrow_shapes.add(key)
            return True
        return False

    def accepts(self, x, down):
        rank, width = down.shape
        rows = x.numel() // width
        return (not torch.are_deterministic_algorithms_enabled()
                and down.device == x.device and down.is_contiguous() and down.dtype == torch.float32
                and x.size(-1) == width and 2048 <= width <= 65536 and width % 128 == 0
                and rank in self.kernels and 16 < rows <= 65535 and rows * width < 2**31)

    def prepare(self, grad, parameter):
        """Probe before dX allocation so two full gradients need not coexist."""
        low = grad.flatten(0, -2)
        rows, rank = low.shape
        weight = parameter
        kernel = self.kernels[rank]
        key = rows, weight.size(1), rank
        if not low.is_contiguous() or low.data_ptr() % 4:
            self.dispatch.skip("layout")
            kernel = None
        elif not self.dispatch.accept(key, lambda: self._select(key, kernel, weight)):
            kernel = None
        elif key in self.narrow_shapes:
            kernel = self.alternate[rank]
        return low, weight, kernel

    def add_rotated(self, dx, prepared, inverse):
        low, weight, kernel = prepared
        if not kernel or self.convrot is None:
            return False
        narrow = kernel is self.alternate.get(low.size(1))
        if not self.convrot.apply(dx, low, weight, narrow, inverse, kernel):
            return False
        self.narrow_calls += int(narrow)
        return True

    def add_input(self, dx, prepared):
        low, weight, kernel = prepared
        if kernel and dx.is_contiguous() and not dx.data_ptr() % 4:
            _launch(kernel, low, weight, dx.view(-1, dx.size(-1)))
            if kernel is self.alternate.get(low.size(1)):
                self.narrow_calls += 1
        else:
            if kernel:
                # dX is allocated after the probe. A rejected output layout
                # must not be reported as a successful kernel launch.
                self.dispatch.counts["used"] -= 1
                self.dispatch.skip("layout")
            dx.add_((low @ weight.bfloat16()).view_as(dx))

    def summary(self):
        report = self.dispatch.summary()
        if self.narrow_calls:
            report["k8_calls"] = self.narrow_calls
        if self.convrot is not None and self.convrot.dispatch.counts:
            report["nvfp4_inverse"] = self.convrot.dispatch.summary()
        # Only publish shapes, with a small fixed bound even for long runs.
        examples = []
        for (rows, width, rank), reason in self.dispatch.seen.items():
            if reason == "mismatch":
                examples.append(dict(rows=rows, columns=width, rank=rank))
                if len(examples) == 3:
                    break
        if examples:
            report["mismatch_shapes"] = examples
        return report


def enable(layers, device, runtime, emit):
    if device.type != "cuda" or torch.version.hip or runtime.get("lora_backward") == "legacy":
        return None
    kernels = {}
    failed = set()
    plan = Plan(kernels)
    if runtime.get("kernel_mode") == "experimental" and runtime.get("nvfp4_backward"):
        from . import convrot_grad

        plan.convrot = convrot_grad.Plan()
    for layer in layers:
        if not layer.int8_up or layer.dropout:
            continue
        rank = layer.int8_up[0]
        if rank in failed:
            continue
        if rank not in kernels:
            try:
                kernels[rank] = _compile(device, rank)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                failed.add(rank)
                emit("warning", message=f"LoRA 输入梯度算子编译失败（{type(exc).__name__}），沿用原生反向")
                continue
        layer.base.lora_grad = plan
    return plan if kernels else None
