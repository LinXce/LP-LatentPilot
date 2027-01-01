"""Anima image-only Cosmos Predict2 computation in the original checkpoint names."""

import math
from contextlib import nullcontext
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from ...files import UserError
from ...kernels.attention import sdpa
from ...models import cuda_ops
from ...models.attention import joint_scope, retain_joint_attention
from ...models.norm_rope import normalized_rotary
from ...models.residual import checkpoint_residual, has_hooks
from ...models.weights import assign, tensors
from .assets import canonical
from .spec import BASE, TARGETS, path, stage_conditioning
from .tokens import CONTEXT_FLOOR

_retain_both = partial(retain_joint_attention, calls=2)


def positions(height, width, head_dim, device, dtype):
    # A single frame has zero temporal phase. The two spatial axes share
    # Cosmos' 4x extrapolation; (frame, row, column) partition one half-head.
    spatial = head_dim // 6
    theta = 10000.0 * 4 ** (spatial / (spatial - 1))
    band = 1 / theta ** (torch.arange(spatial, device=device, dtype=torch.float32) / spatial)
    rows = torch.arange(height, device=device, dtype=torch.float32)[:, None] * band
    cols = torch.arange(width, device=device, dtype=torch.float32)[:, None] * band
    phase = rows.new_zeros((height, width, head_dim // 2))
    phase[..., -2*spatial:-spatial] = rows[:, None]
    phase[..., -spatial:] = cols
    phase = phase.view(1, height * width, 1, -1)
    return phase.cos().to(dtype), phase.sin().to(dtype)


def _modulation(spec, count=3):
    # The shared SiLU has already run once for every branch of every block.
    return nn.Sequential(nn.Identity(), nn.Linear(spec.width, spec.modulation, bias=False),
                         nn.Linear(spec.modulation, count * spec.width, bias=False))


def _norm(x, shift, scale, fast):
    normalized = F.layer_norm(x, (x.size(-1),), eps=1e-6)
    return torch.addcmul(shift, normalized, 1 + scale) if fast else normalized * (1 + scale) + shift


class _Time(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear_1 = nn.Linear(width, width, bias=False)
        self.linear_2 = nn.Linear(width, width*3, bias=False)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class _PreviewKV:
    """One prompt, one immutable adapter snapshot, a bounded set of blocks."""

    def __init__(self, spec, context, budget):
        row_bytes = 2 * context.size(0) * spec.width * context.element_size()
        tokens = context.size(1)
        if budget is None:
            # Preserve the compact, all-or-nothing deterministic path.
            self.layers = spec.depth if spec.depth * row_bytes * tokens <= 64 * 2**20 else 0
            self.padded = False
        else:
            self.padded = tokens < CONTEXT_FLOOR and spec.depth * row_bytes * CONTEXT_FLOOR <= budget
            size = row_bytes * (CONTEXT_FLOOR if self.padded else tokens)
            self.layers = min(spec.depth, budget // size)
        self.entries = {}


class _Attention(nn.Module):
    def __init__(self, spec, *, cross):
        super().__init__()
        dim, width = spec.width, spec.width // spec.heads
        self.heads = spec.heads
        source = spec.text if cross else dim
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(source, dim, bias=False)
        self.v_proj = nn.Linear(source, dim, bias=False)
        self.output_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(width, eps=1e-6)
        self.k_norm = nn.RMSNorm(width, eps=1e-6)
        self.kernels = None

    def _keys(self, context):
        k = self.k_norm(self.k_proj(context).unflatten(-1, (self.heads, -1)))
        v = self.v_proj(context).unflatten(-1, (self.heads, -1))
        return k, v

    def forward(self, x, *, angles=None, context=None, mask=None, cache=None):
        if context is None:
            with cuda_ops.share_input(x) if self.kernels else nullcontext():
                kernels = self.kernels if self.training else None
                shape = (self.heads, -1)
                q = normalized_rotary(self.q_proj(x).unflatten(-1, shape), self.q_norm, angles, kernels)
                k = normalized_rotary(self.k_proj(x).unflatten(-1, shape), self.k_norm, angles, kernels)
                v = self.v_proj(x).unflatten(-1, shape)
        else:
            q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, -1)))
            # Projections have no bias and k_norm maps zero to zero. Project
            # only real positions, then restore the reference softmax width.
            pair = cache.entries.get(self) if cache is not None else None
            projected = pair if pair is not None else self._keys(context)
            k, v = projected
            save = cache is not None and pair is None and len(cache.entries) < cache.layers
            padding = CONTEXT_FLOOR - k.size(1)
            if padding > 0:
                pad = (0, 0, 0, 0, 0, padding)
                k, v = F.pad(k, pad), F.pad(v, pad)
            if save:
                cache.entries[self] = (k, v) if cache.padded or padding <= 0 else projected
        with joint_scope():
            out = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
        return self.output_proj(out.transpose(1, 2).flatten(2))


class _FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer1 = nn.Linear(width, width*4, bias=False)
        self.layer2 = nn.Linear(width*4, width, bias=False)

    def hidden(self, x):
        return F.gelu(self.layer1(x))

    def forward(self, x):
        return self.layer2(self.hidden(x))


class _Block(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.self_attn = _Attention(spec, cross=False)
        self.cross_attn = _Attention(spec, cross=True)
        self.mlp = _FeedForward(spec.width)
        self.adaln_modulation_self_attn = _modulation(spec)
        self.adaln_modulation_cross_attn = _modulation(spec)
        self.adaln_modulation_mlp = _modulation(spec)
        self.fast = False

    def modulations(self, embedded, modulation):
        return tuple(mod(embedded) + modulation for mod in (
            self.adaln_modulation_self_attn, self.adaln_modulation_cross_attn, self.adaln_modulation_mlp,
        ))

    def forward(self, x, conditions, prepared=None, *, defer_down=False):
        embedded, modulation, angles, context, mask, cache = conditions
        fast = self.fast and self.training and torch.is_grad_enabled()

        def branch(value, index, mod, layer, **kwargs):
            params = mod(embedded) + modulation if prepared is None else prepared[index]
            shift, scale, gate = params.chunk(3, dim=-1)
            hidden = _norm(value, shift, scale, fast)
            if defer_down and index == 2:
                return value, gate, layer.hidden(hidden)
            residual = layer(hidden, **kwargs)
            return torch.addcmul(value, residual, gate) if fast else value + residual * gate

        x = branch(x, 0, self.adaln_modulation_self_attn, self.self_attn, angles=angles)
        x = branch(x, 1, self.adaln_modulation_cross_attn, self.cross_attn, context=context, mask=mask,
                   cache=cache)
        return branch(x, 2, self.adaln_modulation_mlp, self.mlp)


class AnimaDiT(nn.Module):
    def __init__(self, spec=BASE):
        super().__init__()
        self.spec = spec
        self.x_embedder = nn.Module()
        self.x_embedder.proj = nn.Sequential(nn.Identity(), nn.Linear(spec.channels+4, spec.width, bias=False))
        self.t_embedder = nn.Sequential(nn.Identity(), _Time(spec.width))
        self.t_embedding_norm = nn.RMSNorm(spec.width, eps=1e-6)
        self.blocks = nn.ModuleList(_Block(spec) for _ in range(spec.depth))
        self.final_layer = nn.Module()
        self.final_layer.adaln_modulation = _modulation(spec, 2)
        self.final_layer.linear = nn.Linear(spec.width, spec.channels, bias=False)
        self.activation_offload = self.preserve_rng = self.retain_attention = False
        self.retained_attention_blocks = 0
        self.gradient_checkpointing = True
        self.pin_checkpoints = True
        self.uncheckpointed_prefix = 0
        self.precompute_modulation = False
        self.preview_kv_budget = None

    def _time(self, timestep, dtype):
        # The shared objective uses [0,1000]. Anima consumes sigma in [0,1].
        half = self.spec.width // 2
        exponents = torch.arange(half, dtype=torch.float32, device=timestep.device)
        frequencies = (-math.log(10000) * exponents / half).exp()
        phase = (timestep.float().reshape(-1, 1) / 1000) * frequencies
        sinusoid = torch.cat((phase.cos(), phase.sin()), dim=1).to(dtype).unsqueeze(1)
        return F.silu(self.t_embedding_norm(sinusoid)), self.t_embedder(sinusoid)

    def _conditions(self, height, width, context, mask, dtype, preview_cache):
        key = (self, context, height, width)
        if preview_cache is not None:
            if torch.is_grad_enabled() or self.training or mask is not None:
                raise UserError("Anima 采样缓存只用于无填充推理")
            if key in preview_cache:
                return preview_cache[key]
        angles = positions(height, width, self.spec.width // self.spec.heads, context.device, dtype)
        context = context.to(dtype)
        attention = None
        if mask is not None:
            context = context.masked_fill(~mask.unsqueeze(-1), 0)
            if mask.size(1) > CONTEXT_FLOOR:
                # Mixed lengths must see exactly the same softmax denominator
                # as they would if evaluated independently.
                floor = torch.arange(mask.size(1), device=mask.device) < CONTEXT_FLOOR
                attention = (mask | floor)[:, None, None, :]
        kv = None
        if preview_cache is not None:
            kv = _PreviewKV(self.spec, context, self.preview_kv_budget)
            preview_cache[key] = (angles, context, attention, kv)
        return angles, context, attention, kv

    def forward(self, latent, timestep, context, *, context_mask=None, skip_layer=-1, preview_cache=None):
        if (latent.ndim != 4 or latent.shape[1] != self.spec.channels or context.ndim != 3
                or latent.size(0) != context.size(0) or latent.size(0) != timestep.numel()
                or not context.size(1) or context.size(2) != self.spec.text
                or context_mask is not None and context_mask.shape != context.shape[:2]):
            raise UserError("Anima 图像、时间步和文本条件的维度不匹配")
        b, c, h, w = latent.shape
        dtype = self.x_embedder.proj[1].weight.dtype
        embedded, modulation = self._time(timestep, dtype)
        conditions = (embedded, modulation, *self._conditions(h, w, context, context_mask, dtype, preview_cache))
        # Input orientation is (channel, dy, dx), plus a zero padding mask.
        x = self.x_embedder.proj(F.pad(latent.to(dtype).flatten(2).transpose(1, 2), (0, 4)))
        use_checkpoint = self.gradient_checkpointing and torch.is_grad_enabled()
        for i, block in enumerate(self.blocks):
            if i == skip_layer:
                continue
            if use_checkpoint and i >= self.uncheckpointed_prefix:
                offload = self.activation_offload and x.is_cuda
                retained = self.retain_attention or i < self.uncheckpointed_prefix + self.retained_attention_blocks
                options = {"context_fn": _retain_both} if retained else {}
                # The three frozen shifts, scales and gates depend only on sigma.
                # Holding them outside checkpoint avoids six repeated projections.
                prepared = block.modulations(embedded, modulation) if self.precompute_modulation else None
                with torch.autograd.graph.save_on_cpu(pin_memory=self.pin_checkpoints) if offload else nullcontext():
                    defer = (block.fast and block.training and not offload
                             and not embedded.requires_grad and not modulation.requires_grad
                             and not has_hooks(block.mlp))
                    down = block.mlp.layer2 if defer else None
                    x = checkpoint_residual(block, x, conditions, prepared, down=down,
                                            addcmul=True, preserve_rng_state=self.preserve_rng, **options)
            else:
                x = block(x, conditions)
        final = self.final_layer.adaln_modulation(embedded) + modulation[..., :2*self.spec.width]
        x = self.final_layer.linear(_norm(x, *final.chunk(2, dim=-1), False))
        # The output head instead emits (dy, dx, channel) within a patch.
        return x.view(b, h, w, 4, c // 4).permute(0, 4, 3, 1, 2).reshape(b, c, h, w)


def _images(part):
    for key, weight, rotation, extras in tensors(part, "transformer"):
        key = canonical("transformer", key)
        if not key.startswith("llm_adapter."):
            yield key, weight, rotation, extras


def load_dit(part, device, dtype, offloaded=0, storage="native", *, spec=BASE,
             accelerate_compression=False, low_vram=False, encoder=None):
    with torch.device("meta"):
        model = AnimaDiT(spec)
    if not 0 <= offloaded <= spec.depth:
        raise UserError("Anima 卸载块数超过模型层数")
    eligible = [path(i, k) + ".weight" for i in range(spec.depth) for k in TARGETS["all"]]
    paged = tuple(eligible[:offloaded * len(TARGETS["all"])])
    return assign(model, part, "transformer", device=device, dtype=dtype, on_cpu=paged,
                  storage=storage, items=_images(part), quantize_if=set(eligible).__contains__,
                  accelerate_compression=accelerate_compression, encoder=encoder,
                  stream_if=stage_conditioning if low_vram else None)
