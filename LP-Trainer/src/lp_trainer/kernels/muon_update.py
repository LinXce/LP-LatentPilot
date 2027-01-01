"""Optional, numerically checked CUDA pointwise operations for MatrixMuon."""
from functools import lru_cache

import torch

from ..models.nvrtc import compile_kernel
from . import muon_source
from .validation import Dispatch


def _chunks(tensors, width):
    for begin in range(0, len(tensors), width):
        size = min(len(tensors) - begin, width)
        yield begin, size


def _arguments(items, begin, size, width):
    return items[begin:begin + size] + [items[begin]] * (width - size)


def _pack(kernel, grads, velocity, momentum, nesterov, width=muon_source.GROUP):
    p = grads[0]
    n = p.numel()
    packed = p.new_empty((len(grads), *p.shape), dtype=torch.bfloat16)
    for start, size in _chunks(grads, width):
        kernel(grid=((n + 255) // 256, size, 1), block=(256, 1, 1),
               args=[packed[start:], n, float(momentum), float(1 - momentum), int(nesterov),
                     *_arguments(grads, start, size, width), *_arguments(velocity, start, size, width)])
    torch.autograd.graph.increment_version(velocity)
    return packed


def _apply(kernel, tensors, delta, decay, alpha, width=muon_source.GROUP):
    n = tensors[0].numel()
    for start, size in _chunks(tensors, width):
        grid = (n + 255) // 256
        kernel(grid=(grid, size, 1), block=(256, 1, 1),
               args=[delta[start:], n, delta.size(-1), delta.stride(-2), delta.stride(-1),
                     float(decay), float(alpha), *_arguments(tensors, start, size, width)])
    torch.autograd.graph.increment_version(tensors)


@lru_cache(maxsize=32)
def _compile(device, width=muon_source.GROUP):
    with torch.cuda.device(device):
        return (compile_kernel(muon_source.pack(width), "lp_muon_pack"),
                compile_kernel(muon_source.apply(width), "lp_muon_apply"))


def _probe(kernels, device, momentum, nesterov, width=muon_source.GROUP):
    """No real optimizer state, parameters or application random numbers here."""
    rng = torch.Generator(device=device).manual_seed(319)
    grad, vel, weight = torch.randn((3, 3, 65, 32), device=device, generator=rng).unbind()
    update = torch.randn((3, 32, 65), device=device, generator=rng, dtype=torch.bfloat16).mT
    next_v = vel.lerp(grad, 1 - momentum)
    ref = (grad.lerp(next_v, momentum) if nesterov else next_v).bfloat16()
    result = _pack(kernels[0], list(grad.unbind()), list(vel.unbind()), momentum, nesterov, width)
    if not torch.equal(next_v, vel) or not torch.equal(result, ref):
        return False
    # An odd tail and a transposed, non-square delta exercise both axes.
    expected = weight.clone()
    torch._foreach_mul_(expected.unbind(), .9875)
    torch._foreach_add_(expected.unbind(), update.float().unbind(), alpha=-.0017)
    _apply(kernels[1], list(weight.unbind()), update, .9875, -.0017, width)
    return torch.equal(weight, expected)


class Plan:
    def __init__(self, device, kernels, auto=False):
        self.device, self.kernels, self.auto = device, kernels, auto
        self.dispatch = Dispatch()
        self.widths = {muon_source.GROUP: kernels}
        self.compact = 0

    def _width(self, count):
        # Pointer argument packing is material for small groups. Keep the full
        # launch for multiple chunks, and never mutate shared kernel state.
        if count > 16 or self.device.type != "cuda":
            return muon_source.GROUP
        width = 4 if count <= 4 else 8 if count <= 8 else 16
        if width not in self.widths:
            try:
                self.widths[width] = _compile(self.device, width)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
                self.widths[width] = None
        return width if self.widths[width] else muon_source.GROUP

    def eligible(self, tensors, velocity, options):
        p = tensors[0]
        if self.auto and p.ndim == 2 and p.size(0) <= p.size(1):
            return self.dispatch.skip("shape_policy")
        if (p.device != self.device or p.ndim != 2 or not 0 < p.numel() * muon_source.GROUP < 2**31
                or any(not x.is_contiguous() or x.dtype != torch.float32 or x.device != p.device or x.shape != p.shape
                       for x in (*tensors, *velocity, *(x.grad for x in tensors)))):
            return self.dispatch.skip("layout")
        width = self._width(len(tensors))
        key = options["momentum"], options["nesterov"], width
        return self.dispatch.accept(key, lambda: _probe(self.widths[width], self.device, *key))

    def direction(self, tensors, velocity, options):
        width = self._width(len(tensors))
        if width < muon_source.GROUP:
            self.compact += 1
        return _pack(self.widths[width][0], [p.grad for p in tensors], velocity,
                     options["momentum"], options["nesterov"], width)

    def apply(self, tensors, delta, decay, alpha):
        if not (delta.is_contiguous() or delta.mT.is_contiguous()):
            delta = delta.contiguous()
        width = self._width(len(tensors))
        _apply(self.widths[width][1], tensors, delta, decay, alpha, width)

    def summary(self):
        return {**self.dispatch.summary(), "compact_calls": self.compact}


def build(device, emit, *, auto=True):
    if device.type != "cuda" or torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
        return None
    device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
    try:
        return Plan(device, _compile(device), auto)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"Muon 算子编译失败（{type(exc).__name__}），保留分组更新")
        return None
