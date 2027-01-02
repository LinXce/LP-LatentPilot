"""Bucketed training and preview inference for MOSS-Image Base and SFT.

Tensor conventions and computations adapted from MOSS-Image-Base
pipeline_moss_image.py (Apache-2.0, see THIRD_PARTY.md). This implementation
operates at the true caption length and checkpoints individual joint blocks.
"""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..data.batches import PrefixMask
from ..files import UserError
from ..kernels.attention import aligned_moss_query, sdpa
from ..kernels.ffn import checkpoint_chunks, partition
from . import cuda_ops
from .attention import joint_scope
from .attention import retain_joint_attention as _retain_attention
from .attention import rotate as rotate
from .norm_rope import normalized_rotary
from .residual import checkpoint_residual
from .weights import assign


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.fused = False

    def forward(self, x):
        if self.fused and self.training and torch.is_grad_enabled():
            return F.rms_norm(x, (x.size(-1),), self.weight, 1e-6)
        raw = x.float()
        rms_inv = torch.rsqrt(raw.square().mean(dim=-1, keepdim=True) + 1e-6)
        return (raw * rms_inv).to(x.dtype) * self.weight


class Coordinates(nn.Module):
    def __init__(self, head_dim, base):
        super().__init__()
        n = head_dim // 8
        self.register_buffer("bands", 1 / (base ** (torch.arange(n, dtype=torch.float32) / n)))

    def forward(self, h, w, length, dtype, mask=None):
        device = self.bands.device
        positions = torch.zeros((h * w + length, 4), dtype=torch.float32, device=device)
        positions[:h*w, 1] = length
        positions[h*w:, 1] = torch.arange(length, device=device)
        grid = positions[:h*w].view(h, w, 4)
        grid[:, :, 2] = torch.arange(h, device=device)[:, None] - (h - 1) / 2
        grid[:, :, 3] = torch.arange(w, device=device) - (w - 1) / 2
        positions = positions.unsqueeze(0)
        if mask is not None:
            positions = positions.expand(mask.shape[0], -1, -1).clone()
            positions[:, :h*w, 1] = mask.sum(1, keepdim=True)
        phase = (positions[..., None] * self.bands.float()).flatten(2).unsqueeze(2)
        return phase.cos().to(dtype), phase.sin().to(dtype)


def gated(hidden, gate):
    gain = 4 * torch.tanh(gate * 0.25) * gate.sigmoid()
    return gain * (25 * torch.tanh(hidden / 25))


class AttentionBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.kernels = None
        self.attention_plan = None
        self.norm1 = Norm(dim)
        self.norm2 = Norm(dim)
        self.q_norm = Norm(dim // heads)
        self.k_norm = Norm(dim // heads)

    def attend(self, q, k, v, angles, mask=None):
        # Q/K are normalized separately for each head before rotary embedding.
        shape = (self.heads, -1)
        kernels = self.kernels if self.training else None
        # Checkpoint replay may run in another thread. Use the same per-block
        # plan before allocating Q and again when dispatching attention.
        plan = self.attention_plan if self.training else None
        tail = plan.query_tail(q, k, v, self.heads, mask) if plan and kernels and "norm_rope" in kernels else 0
        q = normalized_rotary(q.unflatten(-1, shape), self.q_norm, angles, kernels, query_tail=tail)
        k = normalized_rotary(k.unflatten(-1, shape), self.k_norm, angles, kernels)
        v = v.unflatten(-1, shape)
        query, key, value = (t.transpose(1, 2) for t in (q, k, v))
        with joint_scope():
            if tail and query.size(2) == key.size(2) + tail:
                out = aligned_moss_query(plan, query, key, value)
            else:
                # Native normalization, hooks or a trainable gain may have
                # declined the optional tail. Fall back to normal dispatch.
                out = sdpa(query, key, value, attn_mask=mask, plan=plan)
        return out.transpose(1, 2).flatten(2)


class RefineText(AttentionBlock):
    def __init__(self, dim, heads, hidden):
        super().__init__(dim, heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_up = nn.Linear(dim, hidden)
        self.ffn_gate = nn.Linear(dim, hidden)
        self.ffn_down = nn.Linear(hidden, dim)

    def forward(self, value, angles, mask=None):
        q, k, v = self.qkv(self.norm1(value)).chunk(3, dim=-1)
        value = value + self.proj(self.attend(q, k, v, angles, mask))
        normalized = self.norm2(value)
        return value + self.ffn_down(gated(self.ffn_up(normalized), self.ffn_gate(normalized)))


class TextEmbedding(nn.Module):
    def __init__(self, features, dim, heads, hidden):
        super().__init__()
        self.proj = nn.Linear(features, dim)
        self.blocks = nn.ModuleList(RefineText(dim, heads, hidden) for _ in range(2))

    def forward(self, x, angles, mask=None):
        x = self.proj(x)
        for block in self.blocks:
            x = block(x, angles, mask)
        return x


class JointBlock(AttentionBlock):
    def __init__(self, dim, heads, hidden):
        super().__init__(dim, heads)
        self.residual_path = None
        self.retain_projections = False
        self.qkv_plan = None
        self.input_plan = None
        self.gate_plan = None
        self.gate_gradient = self.frozen_ffn = self.residual_plan = None
        self.proj = nn.ModuleDict({k: nn.Linear(dim, dim, bias=False) for k in "qkvo"})
        self.proj["ffn_up_gate"] = nn.Linear(dim, hidden * 2, bias=False)
        self.proj["ffn_down"] = nn.Linear(hidden, dim, bias=False)

    def attention_input(self, x, mod, fast):
        if fast and self.input_plan is not None and self.residual_path is None:
            fused = self.input_plan.apply(x, mod, self.norm1, 0, self.proj["q"])
            if fused is not None:
                return fused
        offset, scale = mod.chunk(6, dim=1)[:2]
        add_product = torch.addcmul if fast else _add_product
        normalized = self.residual_path.normalized(self.norm1, x) if self.residual_path else self.norm1(x)
        return add_product(offset, normalized, 1 + scale), None

    def attention_residual(self, x, angles, mod, mask, fast):
        gain = mod.chunk(6, dim=1)[2]
        add_product = torch.addcmul if fast else _add_product
        y, seed = self.attention_input(x, mod, fast)
        q, k, v = self.project_qkv(y, fast, seed)
        del y, seed
        out = self.attend(q, k, v, angles, mask)
        if fast and self.residual_plan:
            return self.write_projection(self.proj["o"], out, x, gain)
        delta = self.proj["o"](out)
        return self.residual_path.add(x, delta, gain) if self.residual_path else add_product(x, delta, gain)

    def write_projection(self, layer, value, residual, gain, **kwargs):
        if self.residual_plan:
            from ..kernels.moss_boundary import residual_add
            if not kwargs and not value.requires_grad:
                out = self.residual_plan.frozen(layer, value, residual, gain)
                if out is not None:
                    return out
            return residual_add(self, layer, residual, layer(value, **kwargs), gain)
        return torch.addcmul(residual, layer(value, **kwargs), gain)

    def project_qkv(self, y, fast, seed=None):
        with cuda_ops.share_input(y, seed) if fast else nullcontext():
            if fast and self.qkv_plan is not None:
                layers = tuple(self.proj[key] for key in "qkv")
                low = self.qkv_plan.qkv(y, layers)
                if low is not None:
                    return tuple(layer(y, reduced=value) for layer, value in zip(layers, low, strict=True))
            return tuple(self.proj[key](y) for key in "qkv")

    def _feed_input(self, x, mod, fast):
        if fast and self.input_plan is not None and self.residual_path is None:
            fused = self.input_plan.apply(x, mod, self.norm2, 3, self.proj["ffn_up_gate"])
            if fused is not None:
                return fused[0], mod[:, 5:6], fused[1]
        f_offset, f_scale, f_gain = mod.chunk(6, dim=1)[3:]
        add_product = torch.addcmul if fast else _add_product
        normalized = self.residual_path.normalized(self.norm2, x) if self.residual_path else self.norm2(x)
        return add_product(f_offset, normalized, 1 + f_scale), f_gain, None

    def forward(self, x, angles, mod, mask=None, *, cache_gate=None, split_rng=None,
                ffn_width=0, retain=False, defer_down=False, cache_projection=None, compact_qkv=False):
        if ffn_width:
            return checkpoint_chunks(self, x, angles, mod, mask, ffn_width, retain)
        if cache_gate is not None:
            from .moss_ffn import checkpoint_ffn

            return checkpoint_ffn(self, x, angles, mod, mask, cache_gate, cache_projection, compact_qkv)
        fast = self.kernels is not None and self.training and torch.is_grad_enabled()
        if split_rng is not None:
            # Offload one extra hidden state so Q/K/V and the packed FFN
            # need not coexist during backward. Preserve dropout RNG per part.
            x = checkpoint(self.attention_residual, x, angles, mod, mask, fast,
                           use_reentrant=False, preserve_rng_state=split_rng)
            return checkpoint(self.feed_residual, x, mod, fast,
                              use_reentrant=False, preserve_rng_state=split_rng)
        x = self.attention_residual(x, angles, mod, mask, fast)
        return self.feed_residual(x, mod, fast, defer_down=defer_down)

    def feed_residual(self, x, mod, fast, *, defer_down=False):
        add_product = self.residual_path.add if self.residual_path else (torch.addcmul if fast else _add_product)
        y, f_gain, seed = self._feed_input(x, mod, fast)
        if fast and self.frozen_ffn and not y.requires_grad and not defer_down:
            hidden = self.frozen_ffn.frozen(self.proj["ffn_up_gate"], y, seed=seed)
            if hidden is not None:
                return self.write_projection(self.proj["ffn_down"], hidden, x, f_gain)
        with cuda_ops.share_input(y, seed, grouped=False) if seed else nullcontext():
            packed = self.proj["ffn_up_gate"](y)
        del y, seed
        if fast and self.gate_plan and not defer_down:
            down = self.proj["ffn_down"]
            fused = self.gate_plan.apply(packed, self.kernels, down, self.gate_gradient)
            if fused is not None:
                activated, seed = fused
                with cuda_ops.share_input(activated, seed, grouped=False):
                    return self.write_projection(down, activated, x, f_gain)
        if fast and self.kernels and cuda_ops.can_gate(packed):
            activated = cuda_ops.PackedGate.apply(packed, self.kernels, self.gate_gradient)
        else:
            activated = gated(*packed.chunk(2, dim=-1))
        if defer_down:
            return x, f_gain, activated
        if fast and self.residual_plan:
            return self.write_projection(self.proj["ffn_down"], activated, x, f_gain)
        return add_product(x, self.proj["ffn_down"](activated), f_gain)


def _add_product(base, value, scale):
    return base + value * scale


class MossDiT(nn.Module):
    """Input is [B, C, H, W], [B] timesteps and right-padded [B, S, text_dim]."""

    def __init__(self, cfg):
        super().__init__()
        dim, heads, hidden = cfg["dim"], cfg["num_heads"], cfg["ffn_dim"]
        self.half_freq = cfg["freq_dim"] // 2
        if (not self.half_freq or cfg["freq_dim"] % 2 or dim % (heads * 8)
                or cfg["num_layers"] <= 0):
            raise UserError("不兼容的 MOSS 结构参数")
        self.video_embedder = nn.Linear(cfg["latent_channels"], dim)
        self.text_embedder = TextEmbedding(cfg["text_dim"], dim, heads, hidden)
        self.rope = Coordinates(dim // heads, cfg.get("rope_base", 10000.0))
        self.time_embedding = nn.Sequential(nn.Linear(cfg["freq_dim"], dim),
                                            nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, dim * 6)
        self.layers = nn.ModuleList(JointBlock(dim, heads, hidden) for _ in range(cfg["num_layers"]))
        self.video_head_modulation = nn.Linear(dim, dim * 2)
        self.final_norm_video = Norm(dim)
        self.final_linear_video = nn.Linear(dim, cfg["latent_channels"], bias=False)
        self.gradient_checkpointing = True
        self.pin_checkpoints = True
        self.activation_transfer = None
        self.residual_path = self.observation = None
        self._layout_config = dict(cfg)
        self.preserve_rng = False
        self.activation_offload = False
        self.retain_attention = False
        self.retained_attention_blocks = 0
        self.uncheckpointed_prefix = 0
        self.cached_gates = 0
        self.replay_budget = None
        self.joint_forwards = 0
        self.split_checkpoint = False
        self.ffn_chunk_rows = 0
        self.chunked_blocks = 0
        self.gate_blocks = 0

    def adapter_layout(self, targets, blocks, dropout):
        from .moss_layout import projections

        self.preserve_rng = bool(dropout)
        return projections(self._layout_config, targets, blocks), self.video_embedder.weight.device

    def checkpoint_storage(self, offload):
        if not offload:
            return nullcontext()
        if self.pin_checkpoints and self.activation_transfer is not None:
            return self.activation_transfer.context()
        return torch.autograd.graph.save_on_cpu(pin_memory=self.pin_checkpoints)

    def _condition(self, context, h, w, dtype, mask, preview_cache):
        # Only the joint blocks depend on the denoising trajectory. The prompt
        # projection and rotary grid are fixed for one unpadded preview.
        if preview_cache is not None:
            if torch.is_grad_enabled() or self.training or mask is not None:
                raise UserError("采样临时缓存只允许用于无填充的推理")
            key = (self, context, h, w)
            if key in preview_cache:
                return preview_cache[key]
        angles = self.rope(h, w, context.size(1), dtype, mask)
        attention = mask[:, None, None, :] if mask is not None else None
        text = self.text_embedder(context.to(dtype), tuple(v[:, h*w:] for v in angles), attention)
        condition = text, angles, attention
        if preview_cache is not None:
            preview_cache[key] = condition
        return condition

    def _checkpoint(self, block, index, sequence, angles, mod, mask, chunk, gates, cache):
        retained = self.retain_attention or index < self.uncheckpointed_prefix + self.retained_attention_blocks
        if chunk:
            offload = self.activation_offload and sequence.is_cuda
            with self.checkpoint_storage(offload):
                sequence = block(sequence, angles, mod, mask, ffn_width=chunk, retain=retained)
            self.chunked_blocks += 1
            return sequence
        split = cache is not None and hasattr(cache, "qkv") and cache.size
        if (gates or split) and self.training and not self.activation_offload:
            position = index - self.uncheckpointed_prefix
            if split:
                retain = self.replay_budget.boundary(position, cache, block, sequence)
            else:
                retain = None if cache is None else (
                    position < cache.projections and self.replay_budget.retain_group(block, sequence)
                )
            sequence = block(sequence, angles, mod, mask, cache_gate=position < gates,
                             cache_projection=retain,
                             compact_qkv=cache is not None and self.replay_budget.compact)
            self.gate_blocks += position < gates
            return sequence
        # Offload checkpoint inputs only. Nested tensors of the frozen RoPE
        # grid are shared by all blocks, avoiding a second large model copy.
        offload = self.activation_offload and sequence.is_cuda
        with self.checkpoint_storage(offload):
            if offload and self.split_checkpoint:
                sequence = block(sequence, angles, mod, mask, split_rng=self.preserve_rng)
                return sequence
            options = {"context_fn": _retain_attention} if retained and cache is None else {}
            fast = block.kernels is not None and block.training and not mod.requires_grad
            down = block.proj["ffn_down"] if fast and not offload and self.residual_path is None else None
            sequence = checkpoint_residual(block, sequence, angles, mod, mask, down=down,
                                           addcmul=True, preserve_rng_state=self.preserve_rng, **options)
        return sequence

    def forward(self, latent, timestep, context, *, skip_layer=-1, context_mask=None,
                preview_cache=None):
        if (latent.ndim != 4 or context.ndim != 3 or latent.size(0) != context.size(0)
                or not context.size(1) or latent.size(0) != timestep.numel()):
            raise UserError("DiT 输入图像、时间步与文本条件批量不一致或文本为空")
        batch, channels, h, w = latent.shape
        dtype = self.video_embedder.weight.dtype
        scales = torch.arange(self.half_freq, device=latent.device, dtype=torch.float64)
        phase = timestep.reshape(batch, 1).double() * (10000 ** (-scales / self.half_freq))
        t = self.time_embedding(torch.cat((phase.cos(), phase.sin()), 1).float().to(dtype))
        mod = self.shared_block_modulation(t).view(batch, 6, -1)
        offset, scale = self.video_head_modulation(t).view(batch, 2, -1).chunk(2, dim=1)

        image = self.video_embedder(latent.flatten(2).transpose(1, 2).contiguous().to(dtype))
        lengths = ()
        if isinstance(context_mask, PrefixMask):
            context_mask, lengths = context_mask
        text, angles, mask = self._condition(context, h, w, dtype, context_mask, preview_cache)
        sequence = torch.cat((image, text), dim=1)
        if self.residual_path:
            sequence = self.residual_path.enter(sequence)
        observer = self.observation if self.training and torch.is_grad_enabled() else None
        inspect = observer is not None and observer.inspecting
        mask = F.pad(mask, (h*w, 0), value=True) if mask is not None else None
        if self.training and torch.is_grad_enabled():
            if self.activation_transfer is not None:
                self.activation_transfer.begin()
            if lengths and (plan := self.layers[0].attention_plan) is not None:
                mask = plan.training_mask(mask, h * w, lengths, offload=self.activation_offload)
        chunk = (partition(batch, sequence.size(1), self.ffn_chunk_rows)
                 if self.training and not self.preserve_rng else 0)
        cache = None
        # Preview, teacher and calibration passes share GEMM counters but do
        # not contribute training microbatches. Keep the audit scoped to work
        # that can be compared against the checkpoint plan.
        if self.replay_budget is not None:
            self.joint_forwards += 1
        if (self.replay_budget is not None and self.uncheckpointed_prefix < len(self.layers)
                and self.gradient_checkpointing and not chunk
                and self.training and torch.is_grad_enabled() and not self.activation_offload):
            length = sequence.size(1)
            plan = self.layers[self.uncheckpointed_prefix].attention_plan
            padded = plan.query_rows(length) if plan else length
            cache = self.replay_budget.select(batch * length, batch * padded, batch=batch)
        gates = self.cached_gates if cache is None else cache.gates
        for index, block in enumerate(self.layers):
            if index == skip_layer:
                continue
            if (self.gradient_checkpointing and torch.is_grad_enabled()
                    and index >= self.uncheckpointed_prefix):
                sequence = self._checkpoint(block, index, sequence, angles, mod, mask, chunk, gates, cache)
            else:
                sequence = block(sequence, angles, mod, mask)
            if inspect:
                observer.inspect(index, sequence[:, :h*w])
        if inspect:
            observer.inspecting = False
        image = sequence[:, :h*w]
        image = (self.residual_path.normalized(self.final_norm_video, image) if self.residual_path
                 else self.final_norm_video(image))
        image = image * (1 + scale) + offset
        return self.final_linear_video(image).transpose(1, 2).reshape(batch, channels, h, w)


_STAGED = ("text_embedder.", "time_embedding.", "shared_block_modulation", "video_head_modulation")


def load_dit(part, device, dtype, offload_blocks, storage="native", *, accelerate_compression=False,
             low_vram=False, encoder=None):
    with torch.device("meta"):
        model = MossDiT(part["config"])
    if not 0 <= offload_blocks <= len(model.layers):
        raise UserError("runtime.offload_blocks 超出 DiT 层数")
    # Avoid materializing any frozen CPU projection on the GPU at load time.
    on_cpu = tuple(f"layers.{i}.proj." for i in range(offload_blocks))
    return assign(model, part, "transformer", device=device, dtype=dtype, on_cpu=on_cpu,
                  storage=storage, accelerate_compression=accelerate_compression, encoder=encoder,
                  stream_if=(lambda name: name.startswith(_STAGED)) if low_vram else None)
