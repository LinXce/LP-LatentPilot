"""Run-local INT8 GEMM selection and bounded equivalence checks."""
from functools import lru_cache

import torch

from ..models import convrot_mma, int8_ops
from ..models.nvrtc import compile_kernel
from . import gemm_order
from .byte_gemm import direct_group, launch as _launch
from .hardware import int8_gemm, tuned_moss
from .validation import Dispatch


@lru_cache(maxsize=32)
def _compile(device, kind, grouped=False, split=False):
    from .gemm_source import SOURCE

    with torch.cuda.device(device):
        if kind == "inverse":
            return convrot_mma.build(True, inplace=True)
        if kind == "butterfly":
            from ..models.int8_kernels import inplace_inverse

            return inplace_inverse()
        if kind == "direct":
            return compile_kernel("#define LP_DIRECT 1\n" + SOURCE, "lp_int8_gemm")
        narrow = isinstance(kind, tuple)
        rank = kind[0] if narrow else (0 if kind == "lokr" else kind)
        header = f"#define RANK {rank}\n#define LOKR {int(kind == 'lokr')}\n#define LP_LORA_K8 {int(narrow)}\n"
        header += f"#define LP_GROUPED {int(grouped)}\n#define LP_SPLIT {int(split)}\n"
        return compile_kernel(header + SOURCE, "lp_int8_gemm")


def _valid(codes, rhs, steps, scale, backward, rank, *, direct=False):
    rows, inner = codes.shape
    cols = rhs.size(1)
    return (codes.is_cuda and not torch.are_deterministic_algorithms_enabled()
            and codes.dtype == rhs.dtype == torch.int8
            and codes.is_contiguous() and (rhs if direct else rhs.T).is_contiguous()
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


def _probe(kernel, parts, backward, kernels, inverse, adapter, factor, narrow=False, *,
           group=0, split=None, direct=False):
    """Bound workspace to 129 rows. Do not advance the training generator."""
    from ..models import cuda_ops

    codes, rhs, steps, scale = parts
    # This reference product only validates the GEMM. It is never evidence
    # that training used a separate vector decode.
    if kernels and "decode_usage" in kernels:
        kernels = {k: v for k, v in kernels.items() if k != "decode_usage"}
    rng = torch.Generator(device=codes.device).manual_seed(1273)
    rows = min(codes.size(0), 129)
    if direct:
        # The reference still uses the established column-major BLAS layout.
        # Only transpose a strip at once, including during the first shape check.
        chunk = max(128, (2**22 // rhs.size(0)) // 128 * 128)
        accum = torch.empty((rows, rhs.size(1)), device=codes.device, dtype=torch.int32)
        for start in range(0, rhs.size(1), chunk):
            index = slice(start, start + chunk)
            accum[:, index] = cuda_ops.int8_mm(codes[:rows], rhs[:, index].T.contiguous().T)
    else:
        accum = cuda_ops.int8_mm(codes[:rows], rhs)
    trial = torch.empty_like(accum, dtype=torch.bfloat16)
    if split is not None:
        from .moss_split import decode

        high, columns = split
        ref = decode(accum, steps[:rows], scale, high[:rows], columns)
        extra = ()
        if adapter:
            # The full-shape LoRA reduction was checked by plan.accepts.
            # Isolate the new epilogue from BLAS's shape-dependent K order.
            _, up, alpha, _ = adapter
            low = up.new_zeros((rows, up.size(1)))
            low[:, 0].normal_(generator=rng)
            up = torch.empty_like(up).normal_(generator=rng)
            ref.addmm_(low, up.T, alpha=alpha)
            extra = (low, up, alpha)
        _launch(kernel, codes, rhs, steps, scale, trial, False, *extra, group=group, split=split)
    elif factor != 1:
        alpha = adapter[2]
        frozen = cuda_ops._decode(accum, steps[:rows], scale, False, kernels)
        trial.normal_(generator=rng)
        ref = frozen + trial * alpha
        _launch(kernel, codes, rhs, steps, scale, trial, False, alpha=alpha, lokr=True, group=group)
    elif adapter:
        from ..methods.lora_int8 import _launch as up_projection

        _, up, alpha, plan = adapter
        options = dict(device=codes.device, dtype=torch.bfloat16, generator=rng)
        low = torch.randn(rows, up.size(1), **options)
        up = torch.randn(up.shape, **options)
        ref = torch.empty_like(trial)
        up_projection(plan.narrow if narrow else plan.kernel, accum, steps, scale, low, up, ref, alpha)
        _launch(kernel, codes, rhs, steps, scale, trial, False, low, up, alpha, group=group)
    else:
        ref = (int8_ops.decode(accum, steps[:rows], scale, True, kernels, 256)
               if inverse else cuda_ops._decode(accum, steps[:rows], scale, backward, kernels))
        _launch(kernel, codes, rhs, steps, scale, trial, backward, group=group)
        if inverse:
            inverse(trial, steps, trial)
    return ref is not None and torch.equal(trial, ref)


class Plan:
    def __init__(self, device, emit, auto):
        self.device, self.emit, self.auto = device, emit, auto
        self.compiled = {}
        self.dispatch = Dispatch()
        self.forward = self.backward = self.adapted = 0
        self.forward_calls = self.backward_calls = 0
        self.separate_addmm = 0
        self.narrow_calls = 0
        self.hardware = None
        self.token_order = None
        self.grouped = Dispatch()
        self.grouped_shapes = {}
        self.direct = Dispatch()
        self.adapter_dx = None
        self.gradient_rows = 0
        self.streamed = 0

    def _get(self, kind, grouped=False, split=False):
        key = ("grouped", kind) if grouped else kind
        if split:
            key = ("split", key)
        if key not in self.compiled:
            try:
                self.compiled[key] = _compile(self.device, kind, grouped, split)
            except torch.cuda.OutOfMemoryError:
                raise
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                fallback = "沿用原遍历顺序" if grouped else "沿用分步计算"
                self.emit("warning", message=f"INT8 融合矩阵算子编译失败（{type(exc).__name__}），{fallback}")
                self.compiled[key] = None
        return self.compiled[key]

    def project(self, parts, base, backward, adapter=None, cache_rows=0, *, factor=1, split=None):
        if backward:
            self.backward_calls += 1
        else:
            self.forward_calls += 1
        codes, rhs, steps, scale = parts
        rows, inner = codes.shape
        cols = rhs.size(1)
        rank = adapter[1].size(1) if adapter and factor == 1 else 0
        separated = split is not None
        if separated:
            high, columns = split
            if (backward or factor != 1 or base.rotation or high.shape != (rows, 2)
                    or columns.shape != (cols, 2) or high.dtype != torch.float32 or columns.dtype != torch.int8
                    or not high.is_contiguous() or not columns.is_contiguous()
                    or high.data_ptr() % 8 or columns.data_ptr() % 2
                    or not high.device == codes.device == columns.device):
                return self.dispatch.skip("layout")
        if factor != 1:
            if not adapter or factor not in (8, 16) or backward or cols % factor:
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
        kernel = self._get("lokr" if factor != 1 else rank, split=separated)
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
                kernel = self._get(0, split=separated)
                if not kernel:
                    return self.dispatch.skip("compiler")
                native_addmm, adapter, rank = adapter, None, 0
            elif factor == 1 and plan.kernel_for(out, alpha) is not plan.kernel:
                narrow = True
                kernel = self._get((rank, 8), split=separated)
                if not kernel:
                    return self.dispatch.skip("compiler")
        signature = (inner, cols, scale.numel(), backward, rotate, rank, factor,
                     adapter[2] if adapter else None, narrow, separated)
        if not self.dispatch.accept(signature, lambda: _probe(
                kernel, parts, backward, base.kernels, inverse, adapter, factor, narrow, split=split)):
            return None
        group = 0
        if self.token_order:
            group = gemm_order.token_group(self.token_order.hardware, (rows + 127) // 128, inner, cols)
        elif self.hardware:
            group = gemm_order.group_size(self.hardware, (rows + 127) // 128, inner, cols)
        if group:
            kind = "lokr" if factor != 1 else ((rank, 8) if narrow else rank)
            candidate = self._get(kind, grouped=True, split=separated)
            # Probe two adjacent slabs in the same 129-row workspace. On
            # mismatch only the new order is rejected, not the validated GEMM.
            if candidate is None:
                self.grouped.skip("compiler")
                group = 0
            elif self.grouped.accept(signature, lambda: _probe(
                    candidate, parts, backward, base.kernels, inverse, adapter, factor, narrow, group=1, split=split)):
                kernel = candidate
                self.grouped_shapes[inner, cols] = self.grouped_shapes.get((inner, cols), 0) + 1
            else:
                group = 0
        if self.token_order:
            self.token_order.record(rows, inner, cols, group)
        if adapter:
            if factor != 1:
                # Keep BLAS's full-shape reduction order. The projection writes
                # into the final BF16 buffer. Dequantization consumes it in place.
                torch.mm(low.view(-1, up.size(1)), up.T, out=out.view(-1, up.size(0)))
                _launch(kernel, codes, rhs, steps, scale, out, False, alpha=alpha, lokr=True, group=group)
            else:
                _launch(kernel, codes, rhs, steps, scale, out, False, low.flatten(0, -2), up, alpha,
                        group=group, split=split)
            self.adapted += 1
            self.narrow_calls += int(narrow)
            plan.fused_calls += 1
        else:
            _launch(kernel, codes, rhs, steps, scale, out, backward, group=group, split=split)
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

    def _direct_kernels(self, parts, base):
        codes, weight, steps, scale = parts
        rows, inner = codes.shape
        cols = weight.size(1)
        if self.auto and not (256 <= rows <= 32768 and 1024 <= inner <= 16384 and 1024 <= cols <= 16384):
            return self.direct.skip("shape_policy")
        if not _valid(codes, weight, steps, scale, True, 0, direct=True):
            return self.direct.skip("layout")
        variant = None
        if base.rotation:
            variant = base.kernels.get("convrot_impl")
            if variant not in ("butterfly", "mma") or not int8_ops.has_inverse(base.kernels, cols, base.rotation):
                return self.direct.skip("rotation")
        kernel = self._get("direct")
        inverse = self._get("butterfly" if variant == "butterfly" else "inverse") if variant else None
        if not kernel or (variant and not inverse):
            return self.direct.skip("compiler")
        signature = (inner, cols, variant)
        if not self.direct.accept(signature, lambda: _probe(
                kernel, parts, True, base.kernels, inverse, None, 1, group=1, direct=True)):
            return None
        return kernel, inverse, variant

    def input_gradient(self, parts, base, *, lora=None):
        """Try dY @ W without materializing W.T. Keep the old projection available on rejection."""
        launch = self._direct_kernels(parts, base)
        if launch is None:
            return None
        kernel, inverse, variant = launch
        codes, weight, steps, scale = parts
        rows, cols = codes.size(0), weight.size(1)
        out = codes.new_empty((rows, cols), dtype=torch.bfloat16)
        group = direct_group(rows)
        if self.token_order:
            tuned = gemm_order.token_group(self.token_order.hardware, (rows + 127) // 128, codes.size(1), cols)
            self.token_order.record(rows, codes.size(1), cols, tuned if tuned != group else 0)
            group = tuned or group
        if lora is None or self.adapter_dx is None or not self.adapter_dx.apply(
                parts, out, base.lora_grad, lora, kernel, variant, inverse, group):
            _launch(kernel, codes, weight, steps, scale, out, True, group=group)
            if inverse:
                inverse(out, steps, out)
            if lora is not None:
                base.lora_grad.add_input(out, lora)
        self.backward += 1
        self.backward_calls += 1
        self.dispatch.counts["used"] += 1
        return out

    def stream_native(self, x, base, lora):
        if (not self.gradient_rows or base.weight.shape != (16384, 3072)
                or base.weight.dtype != torch.int8 or base.relative is not None
                or not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or not x.ndim or x.size(-1) != 16384 or not 3072 <= x.numel() // 16384 <= 32768
                or torch.are_deterministic_algorithms_enabled()
                or base.scale is None or base.scale.dtype != torch.float32
                or base.scale.shape not in ((1, 1), (16384, 1))):
            return None
        weight = base.stored_weight(x.device)
        scale = base.scale.to(x.device).contiguous()
        return self.stream_gradient(x, weight, scale, base, lora=lora)

    def stream_gradient(self, x, weight, scale, base, *, lora=None):
        """One weight expansion and one output. Quantize dY rows only as they are consumed."""
        from ..models import cuda_ops

        tile = self.gradient_rows
        if (not tile or not x.ndim or not x.is_contiguous() or not cuda_ops._bf16_cuda(x)
                or x.size(-1) not in cuda_ops._ROW_WIDTHS or not base.kernels or "quantize" not in base.kernels
                or scale.device != x.device or scale.dtype != torch.float32 or not scale.is_contiguous()
                or scale.numel() not in (1, x.size(-1))):
            return None
        flat = x.view(-1, x.size(-1))
        # Overwrite one private scratch slice in stream order. Per-row
        # multipliers stay available for the complete adapter epilogue.
        scratch = flat.new_empty((min(tile, flat.size(0)), flat.size(1)), dtype=torch.int8)
        full_steps = flat.new_empty((flat.size(0), 1), dtype=torch.float32)
        for start in range(0, flat.size(0), tile):
            sl = slice(start, start + tile)
            rows, steps = flat[sl], full_steps[sl]
            codes = scratch if rows.size(0) == tile else scratch[:rows.size(0)]
            cuda_ops._encode_rows(rows, scale, True, base.kernels, codes, steps)
            if not start:
                launch = self._direct_kernels((codes, weight, steps, scale), base)
                if launch is None:
                    return None
                kernel, inverse, variant = launch
                out = flat.new_empty((flat.size(0), weight.size(1)))
            dst = out[sl]
            _launch(kernel, codes, weight, steps, scale, dst, True, group=direct_group(codes.size(0)))
            if inverse and lora is None:
                inverse(dst, steps, dst)
        del codes, scratch
        if lora is not None:
            merged = inverse and self.adapter_dx and self.adapter_dx.rotated_tail(
                out, base.lora_grad, lora, variant, inverse, streamed_inner=weight.size(0))
            if not merged:
                if inverse:
                    inverse(out, full_steps, out)
                base.lora_grad.add_input(out, lora)
        self.backward += 1
        self.streamed += 1
        self.backward_calls += 1
        self.dispatch.counts["used"] += 1
        return out

    def summary(self):
        stats = dict(**self.dispatch.summary(), forward=self.forward, backward=self.backward,
                     forward_calls=self.forward_calls, backward_calls=self.backward_calls,
                     adapted=self.adapted, separate_addmm=self.separate_addmm, k8_calls=self.narrow_calls,
                     grouped_calls=self.grouped.counts["used"])
        if self.direct.counts:
            stats["direct_input"] = self.direct.summary()
            stats["signatures"] += len(self.direct.seen)
        if self.streamed:
            stats.update(streamed=self.streamed, tile_rows=self.gradient_rows)
        if self.adapter_dx and (adapter := self.adapter_dx.summary()):
            stats["adapter_input"] = adapter
        if self.hardware:
            shapes = {f"{k}x{n}": v for (k, n), v in self.grouped_shapes.items()}
            stats["grouped"] = dict(**self.grouped.summary(), sm=self.hardware.sm, l2_bytes=self.hardware.l2,
                                    shapes=shapes)
        return stats


def enable(model, device, runtime, emit):
    from ..models.quant import FrozenProjection

    mode = runtime.get("int8_gemm", "auto")
    if mode == "legacy" or device.type != "cuda" or torch.version.hip:
        return None
    cap = torch.cuda.get_device_capability(device)
    auto = mode == "auto"
    if not int8_gemm(cap, auto):
        emit("kernel_fallback", operator="int8_gemm", reason="device")
        return None
    plan = Plan(device, emit, auto)
    hardware = gemm_order.hardware(device) if tuned_moss(cap) or runtime.get("moss_tile_order") else None
    if tuned_moss(cap):
        plan.gradient_rows = gemm_order.gradient_rows(hardware)
    if (tuned_moss(cap) and runtime.get("lora_backward") != "legacy"
            and runtime.get("lora_forward") != "legacy"):
        from . import int8_adapter_dx

        plan.adapter_dx = int8_adapter_dx.Plan()
    if runtime.get("moss_tile_order") or (tuned_moss(cap) and runtime.get("kernel_mode") == "experimental"):
        from ..models.moss import MossDiT

        if isinstance(model, MossDiT):
            plan.hardware = hardware
            if plan.hardware and runtime.get("moss_tile_order"):
                plan.token_order = gemm_order.TokenOrder(plan.hardware)
    count = 0
    for p in model.modules():
        if (type(p) is FrozenProjection and p.kernels and p.weight.dtype == torch.int8
                and not p.embedding and p.relative is None):
            p.gemm_plan = plan
            count += 1
    return plan if count else None
