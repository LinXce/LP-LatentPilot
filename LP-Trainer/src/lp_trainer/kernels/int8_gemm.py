"""Run-local INT8 GEMM selection and bounded equivalence checks."""
from functools import lru_cache

import torch

from ..models import convrot_mma, int8_ops
from ..models.nvrtc import compile_kernel
from .validation import Dispatch


@lru_cache(maxsize=16)
def _compile(device, kind):
    from .gemm_source import SOURCE

    with torch.cuda.device(device):
        if kind == "inverse":
            return convrot_mma.build(True, inplace=True)
        narrow = isinstance(kind, tuple)
        rank = kind[0] if narrow else (0 if kind == "lokr" else kind)
        header = f"#define RANK {rank}\n#define LOKR {int(kind == 'lokr')}\n#define LP_LORA_K8 {int(narrow)}\n"
        return compile_kernel(header + SOURCE, "lp_int8_gemm")


def _launch(kernel, codes, rhs, steps, scale, out, backward, low=None, up=None, alpha=1., *, lokr=False):
    rows, cols = out.shape
    args = [codes, rhs, steps, scale, out, rows, cols, codes.size(1) // 16,
            0 if backward else scale.numel()]
    if lokr:
        args.append(float(alpha))
    elif up is not None:
        args.extend((low, up, float(alpha)))
    kernel(grid=(cols // 128, (rows + 127) // 128, 1), block=(128, 1, 1), args=args)


def _valid(codes, rhs, steps, scale, backward, rank):
    rows, inner = codes.shape
    cols = rhs.size(1)
    return (codes.is_cuda and not torch.are_deterministic_algorithms_enabled()
            and codes.dtype == rhs.dtype == torch.int8
            and codes.is_contiguous() and rhs.T.is_contiguous()
            and 0 < rows <= 65535 and rows * max(inner, cols) < 2**31
            and 128 <= inner <= 65536 and inner % 64 == 0 and rhs.size(0) == inner
            and 128 <= cols <= 65536 and cols % 128 == 0 and inner * cols < 2**31
            and not (codes.data_ptr() % 16 or rhs.data_ptr() % 16)
            and steps.dtype == scale.dtype == torch.float32
            and steps.is_contiguous() and steps.numel() == rows and scale.is_contiguous()
            and (backward or scale.numel() == 1 or (scale.numel() == cols and scale.data_ptr() % 8 == 0))
            and rhs.device == codes.device == steps.device == scale.device
            and rank in (0, 16, 32, 64))


def _auto(rows, inner, cols, rank, low_vram):
    # Wide reductions amortize the original epilogue. The tiled reference
    # under a low-memory budget pays for more, smaller BLAS launches.
    return (rows >= 1024 and cols >= 2048 and
            (inner <= 4096 or (low_vram and inner <= 8192 and rank <= 32)))


def _probe(kernel, parts, backward, kernels, inverse, adapter, factor, narrow=False):
    """Bound workspace to 129 rows. Do not advance the training generator."""
    from ..models import cuda_ops

    codes, rhs, steps, scale = parts
    rng = torch.Generator(device=codes.device).manual_seed(1273)
    rows = min(codes.size(0), 129)
    accum = cuda_ops.int8_mm(codes[:rows], rhs)
    trial = torch.empty_like(accum, dtype=torch.bfloat16)
    if factor != 1:
        alpha = adapter[2]
        frozen = cuda_ops._decode(accum, steps[:rows], scale, False, kernels)
        trial.normal_(generator=rng)
        ref = frozen + trial * alpha
        _launch(kernel, codes, rhs, steps, scale, trial, False, alpha=alpha, lokr=True)
    elif adapter:
        from ..methods.lora_int8 import _launch as up_projection

        _, up, alpha, plan = adapter
        options = dict(device=codes.device, dtype=torch.bfloat16, generator=rng)
        low = torch.randn(rows, up.size(1), **options)
        up = torch.randn(up.shape, **options)
        ref = torch.empty_like(trial)
        up_projection(plan.narrow if narrow else plan.kernel, accum, steps, scale, low, up, ref, alpha)
        _launch(kernel, codes, rhs, steps, scale, trial, False, low, up, alpha)
    else:
        ref = (int8_ops.decode(accum, steps[:rows], scale, True, kernels, 256)
               if inverse else cuda_ops._decode(accum, steps[:rows], scale, backward, kernels))
        _launch(kernel, codes, rhs, steps, scale, trial, backward)
        if inverse:
            inverse(trial, steps, trial)
    return ref is not None and torch.equal(trial, ref)


class Plan:
    def __init__(self, device, emit, auto):
        self.device, self.emit, self.auto = device, emit, auto
        self.compiled = {}
        self.dispatch = Dispatch()
        self.forward = self.backward = self.adapted = 0
        self.separate_addmm = 0
        self.narrow_calls = 0

    def _get(self, key):
        if key not in self.compiled:
            try:
                self.compiled[key] = _compile(self.device, key)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                self.emit("warning", message=f"INT8 融合矩阵算子编译失败（{type(exc).__name__}），沿用分步计算")
                self.compiled[key] = None
        return self.compiled[key]

    def project(self, parts, base, backward, adapter=None, cache_rows=0, *, factor=1):
        codes, rhs, steps, scale = parts
        rows, inner = codes.shape
        cols = rhs.size(1)
        rank = adapter[1].size(1) if adapter and factor == 1 else 0
        if factor != 1:
            if not adapter or factor != 8 or backward or cols % factor:
                return self.dispatch.skip("factor")
            low, up = adapter[:2]
            if (low.dtype != torch.bfloat16 or up.dtype != low.dtype or low.device != codes.device
                    or up.device != codes.device or not low.is_contiguous() or not up.is_contiguous()
                    or up.ndim != 2 or up.size(0) != cols // factor or not up.size(1)
                    or low.numel() != rows * factor * up.size(1) or low.shape[-2:] != (factor, up.size(1))):
                return self.dispatch.skip("layout")
        if self.auto and not _auto(rows, inner, cols, rank, base.low_vram):
            return self.dispatch.skip("shape_policy")
        if not _valid(codes, rhs, steps, scale, backward, rank):
            return self.dispatch.skip("layout")
        rotate = base.rotation if backward else 0
        if rotate and (base.kernels.get("convrot_impl") != "mma" or
                       not int8_ops.has_inverse(base.kernels, cols, rotate)):
            return self.dispatch.skip("rotation")
        kernel = self._get("lokr" if factor != 1 else rank)
        inverse = self._get("inverse") if rotate else None
        if not kernel or (rotate and not inverse):
            return self.dispatch.skip("compiler")
        capacity = cache_rows if rows <= cache_rows <= rows + rows // 8 else rows
        out = codes.new_empty((capacity, cols), dtype=torch.bfloat16)[:rows]
        native_addmm = None
        narrow = False
        if adapter:
            low, up, alpha, plan = adapter
            if factor == 1 and not plan.accepts(None, out, rank, alpha, count=False):
                # A different BLAS reduction order rejects only the LoRA
                # epilogue. Validate the base GEMM independently and reuse its
                # BF16 output for the original full-shape adapter operation.
                kernel = self._get(0)
                if not kernel:
                    return self.dispatch.skip("compiler")
                native_addmm, adapter, rank = adapter, None, 0
            elif factor == 1 and plan.kernel_for(out, alpha) is not plan.kernel:
                narrow = True
                kernel = self._get((rank, 8))
                if not kernel:
                    return self.dispatch.skip("compiler")
        signature = inner, cols, scale.numel(), backward, rotate, rank, factor, adapter[2] if adapter else None, narrow
        if not self.dispatch.accept(signature, lambda: _probe(
                kernel, parts, backward, base.kernels, inverse, adapter, factor, narrow)):
            return None
        if adapter:
            if factor != 1:
                # Keep BLAS's full-shape reduction order. The projection writes
                # into the final BF16 buffer. Dequantization consumes it in place.
                torch.mm(low.view(-1, up.size(1)), up.T, out=out.view(-1, up.size(0)))
                _launch(kernel, codes, rhs, steps, scale, out, False, alpha=alpha, lokr=True)
            else:
                _launch(kernel, codes, rhs, steps, scale, out, False, low.flatten(0, -2), up, alpha)
            self.adapted += 1
            self.narrow_calls += int(narrow)
            plan.fused_calls += 1
        else:
            _launch(kernel, codes, rhs, steps, scale, out, backward)
            if inverse:
                inverse(out, steps, out)
            if native_addmm:
                low, up, alpha, plan = native_addmm
                out.addmm_(low.flatten(0, -2), up.T, alpha=alpha)
                plan.fallback_calls += 1
                self.separate_addmm += 1
        if backward:
            self.backward += 1
        else:
            self.forward += 1
        return out

    def summary(self):
        return dict(**self.dispatch.summary(), forward=self.forward, backward=self.backward,
                    adapted=self.adapted, separate_addmm=self.separate_addmm, k8_calls=self.narrow_calls)


def enable(model, device, runtime, emit):
    from ..models.quant import FrozenProjection

    mode = runtime.get("int8_gemm", "auto")
    if mode == "legacy" or device.type != "cuda" or torch.version.hip:
        return None
    cap = torch.cuda.get_device_capability(device)
    auto = mode == "auto"
    if cap[0] < 8 or (auto and cap != (12, 0)):
        emit("kernel_fallback", operator="int8_gemm", reason="device")
        return None
    plan = Plan(device, emit, auto)
    count = 0
    for p in model.modules():
        if (type(p) is FrozenProjection and p.kernels and p.weight.dtype == torch.int8
                and not p.embedding and p.relative is None):
            p.gemm_plan = plan
            count += 1
    return plan if count else None
