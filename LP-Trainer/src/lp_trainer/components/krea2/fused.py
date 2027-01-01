"""Optional Krea 2 CUDA BF16 training path. Keep Diffusers attention dispatch and LP projections."""

from functools import lru_cache

import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from ...kernels.attention import sdpa
from ...kernels.hardware import native_bf16
from ...models.attention import joint_scope
from ...models.cuda_ops import share_input
from ...models.nvrtc import compile_kernel
from ...models.quant import FrozenProjection, rotate_groups
from .spec import FFN, WIDTH


@lru_cache(maxsize=4)
def _compile(device):
    from . import fused_sources

    with torch.cuda.device(device):
        return {name: compile_kernel(getattr(fused_sources, name.upper()), "k2_" + name)
                for name in ("mod", "rope", "gate")}


def enable(model, device, emit):
    """Called after all frozen weights are placed, before adapter insertion."""
    if device.type != "cuda" or torch.version.hip:
        return False
    try:
        if not native_bf16(torch.cuda.get_device_capability(device)):
            return False
        kernels = _compile(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        emit("warning", message=f"Krea 2 融合算子不可用（{type(exc).__name__}），继续使用原生算子")
        return False
    model.fast_blocks = kernels
    return True


def _frozen(tensor, x, shape, dtype):
    return (tensor.device == x.device and tensor.dtype == dtype and tensor.shape == shape
            and tensor.is_contiguous() and not tensor.requires_grad)


def eligible(block, x, mod, angles):
    """Deny nonstandard layouts, unfrozen norm/modulation and overflowing CUDA indices."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 3 and x.size(-1) == WIDTH
            and x.is_contiguous() and 0 < x.size(0) * x.size(1) * FFN < 2**31
            and x.size(0) * 6 * WIDTH < 2**31
            and _frozen(mod, x, (x.size(0), 1, 6 * WIDTH), torch.bfloat16)
            and _frozen(block.scale_shift_table, x, (6, WIDTH), torch.bfloat16)
            and all(_frozen(t, x, (x.size(1), 128), torch.float32) for t in angles)):
        return False
    attn = block.attn
    return (attn.head_dim == 128 and attn.num_heads == 48 and attn.num_kv_heads == 12
            and all(norm.eps == 1e-5 and _frozen(norm.weight, x, (n,), torch.float32)
                    for norm, n in ((block.norm1, WIDTH), (block.norm2, WIDTH),
                                    (attn.norm_q, 128), (attn.norm_k, 128))))


def _projected(x, ref):
    if (x.device != ref.device or x.dtype != torch.bfloat16 or not 0 < x.numel() < 2**31
            or x.ndim != 3 or x.shape[:2] != ref.shape[:2]):
        raise RuntimeError("Krea 2 加速投影要求同设备的 BF16 张量")
    return x.contiguous()


def _mod(kernel, x, weight, mod, inverse, offset, grad=None):
    out = torch.empty_like(x)
    dy = x if grad is None else grad.contiguous()
    kernel(grid=(inverse.numel(), 1, 1), block=(256, 1, 1),
           args=[x, weight, mod, dy, inverse, out, x.size(1), offset, int(grad is not None)])
    return out


class _Modulated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, mod, offset, kernel):
        inverse = x.new_empty(x.shape[:2], dtype=torch.float32)
        y = _mod(kernel, x, weight, mod, inverse, offset)
        ctx.save_for_backward(x, weight, mod, inverse)
        ctx.kernel, ctx.offset = kernel, offset
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _mod(ctx.kernel, *ctx.saved_tensors, ctx.offset, grad), None, None, None, None


def _rope(kernel, x, weight, cos, sin, inverse, grad=None):
    out = torch.empty_like(x)
    dy = x if grad is None else grad.contiguous()
    rows = inverse.numel()
    kernel(grid=((rows + 7) // 8, 1, 1), block=(256, 1, 1),
           args=[x, weight, cos, sin, dy, inverse, out, rows, x.size(2), x.size(1), int(grad is not None)])
    return out


class _Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, cos, sin, kernel):
        inverse = x.new_empty(x.shape[:3], dtype=torch.float32)
        out = _rope(kernel, x, weight, cos, sin, inverse)
        ctx.save_for_backward(x, weight, cos, sin, inverse)
        ctx.kernel = kernel
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return _rope(ctx.kernel, *ctx.saved_tensors, grad), None, None, None, None


class _Gated(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, value, silu, kernel):
        if gate.shape != value.shape:
            raise RuntimeError("Krea 2 门控通道数不匹配")
        out = torch.empty_like(gate)
        n = gate.numel()
        # The first adapted layer may train just one branch. dValue only
        # needs the gate, so the larger FFN value need not stay live.
        ctx.save_for_backward(gate, value if ctx.needs_input_grad[0] else None)
        ctx.silu, ctx.kernel = silu, kernel
        kernel(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1),
               args=[gate, value, gate, out, out, n, silu, 0])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, value = ctx.saved_tensors
        dg = torch.empty_like(gate) if ctx.needs_input_grad[0] else None
        dv = torch.empty_like(gate) if ctx.needs_input_grad[1] else None
        flags = int(dg is not None) + 2 * int(dv is not None)
        n = gate.numel()
        # NVRTC accepts device pointers. Inactive inputs/outputs alias valid
        # storage and are never dereferenced by the corresponding branch.
        ctx.kernel(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1),
                   args=[gate, gate if value is None else value, grad.contiguous(),
                         dv if dg is None else dg, dg if dv is None else dv, n, ctx.silu, flags])
        return dg, dv, None, None


def _attention(attn, q, k, v, mask):
    from diffusers.models.attention_dispatch import dispatch_attention_fn

    backend = attn.processor._attention_backend
    parallel = attn.processor._parallel_config
    # Native GQA avoids expanding K and V from 12 to 48 heads. Never risk a
    # quadratic math fallback or override a custom Diffusers dispatch policy.
    choose = getattr(torch, "_fused_sdp_choice", None)
    if backend is None and parallel is None and q.is_cuda and callable(choose):
        query, key, value = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        try:
            selected = choose(query, key, value, mask, 0., False, enable_gqa=True)
            from torch.nn.attention import SDPBackend

            if selected in (int(SDPBackend.FLASH_ATTENTION), int(SDPBackend.CUDNN_ATTENTION)):
                out = sdpa(query, key, value, mask, enable_gqa=True)
                return out.transpose(1, 2)
        except torch.cuda.OutOfMemoryError:
            raise
        except (TypeError, AttributeError, NotImplementedError):
            pass
        except RuntimeError as exc:
            if not any(tag in str(exc).lower() for tag in ("unsupported", "not supported", "no viable backend",
                                                          "no available kernel", "no execution plans")):
                raise
    groups = attn.num_heads // attn.num_kv_heads
    return dispatch_attention_fn(q, k.repeat_interleave(groups, dim=2), v.repeat_interleave(groups, dim=2),
                                 attn_mask=mask, backend=backend, parallel_config=parallel)


def forward(block, kernels, x, time, angles, mask, *, split_rng=None, defer_down=False):
    # Use each original projection, preserving LoRA/LoKr, dropout order and paging.
    mod = time.unflatten(-1, (6, -1)) + block.scale_shift_table
    if split_rng is not None:
        # Save a second CPU activation so backward can discard all attention
        # intermediates before replaying the two 16K-wide FFN branches.
        x = checkpoint(_attend, block, kernels, x, mod, angles, mask, use_reentrant=False,
                       preserve_rng_state=split_rng)
        return checkpoint(_feed, block, kernels, x, mod, use_reentrant=False,
                          preserve_rng_state=split_rng)
    return _feed(block, kernels, _attend(block, kernels, x, mod, angles, mask), mod, defer_down=defer_down)


def _attend(block, kernels, x, mod, angles, mask):
    attn = block.attn
    z = _Modulated.apply(x, block.norm1.weight, mod, 0, kernels["mod"])
    with share_input(z):
        q = _projected(attn.to_q(z), x).unflatten(-1, (attn.num_heads, attn.head_dim))
        k = _projected(attn.to_k(z), x).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        v = attn.to_v(z).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        gate = _projected(attn.to_gate(z), x)
    del z
    q = _Rotary.apply(q, attn.norm_q.weight, *angles, kernels["rope"])
    k = _Rotary.apply(k, attn.norm_k.weight, *angles, kernels["rope"])
    with joint_scope():
        y = _attention(attn, q, k, v, mask)
    y = _Gated.apply(gate, _projected(y.flatten(2), x), 0, kernels["gate"])
    return x + mod[..., 2, :] * attn.to_out[0](y)


def _feed(block, kernels, x, mod, *, defer_down=False):
    ff = block.ff
    z = _Modulated.apply(x, block.norm2.weight, mod, 3, kernels["mod"])
    with share_input(z):
        y = _Gated.apply(_projected(ff.gate(z), x), _projected(ff.up(z), x), 1, kernels["gate"])
    del z
    if defer_down:
        return x, mod[..., 5, :], y
    down = ff.down
    # A frozen, rotated down projection does not need the original y for
    # backward. Release it before materializing the dense BF16 weight. An
    # adapter on this projection still receives the original activation.
    if (type(down) is FrozenProjection and down.low_vram and down.rotation
            and down.kernels is None and not down._forward_hooks and not down._forward_pre_hooks
            and not down._backward_hooks and not down._backward_pre_hooks):
        y = rotate_groups(y, down.rotation)
        return x + mod[..., 5, :] * down(y, pre_rotated=True)
    return x + mod[..., 5, :] * down(y)
