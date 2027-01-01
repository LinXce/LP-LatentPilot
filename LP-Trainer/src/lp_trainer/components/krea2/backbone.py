"""Worker-only K2 partitions. The two parts are never allocated in VRAM together."""

from contextlib import nullcontext
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from ...files import UserError
from ...models.attention import retain_attention, retain_joint_attention
from ...models.residual import checkpoint_residual
from ...models.projection_storage import COMPRESSED_STORAGE
from ...models.weights import assign, tensors
from .spec import PATHS, dit_key, projection, stage_conditioning


def _items(part, *, text, device, dtype, on_cpu=(), compress=False):
    # Filter by header before requesting ANY payload. The text encoder needs
    # only its fusion weights, even when combined with the 24 GiB denoiser.
    def select(raw):
        name = dit_key(raw)
        return name if name.startswith(("text_fusion.", "txt_in.")) == text else None

    stream = text or (compress and not part.get("quantization"))
    for name, value, rotation, extras in tensors(part, "transformer", select=select, stream=stream):
        if name.endswith(".scale_shift_table") and value.ndim == 1:
            value = value.view(6, -1)
        if "block_scale" in extras:
            from ...models.nvfp4_storage import PackedProjection

            where = "cpu" if name.startswith(on_cpu) else device
            value = PackedProjection(value, dtype=dtype, **extras).to(where)
            extras = {}
        yield name, value, rotation, extras


def _is_block_projection(name):
    return name.startswith("transformer_blocks.") and (".attn.to_" in name or ".ff." in name)


def _fp32(name):
    return ".norm" in name


def _structure():
    from diffusers import Krea2Transformer2DModel

    # Use explicit library classes, never remote code, pickle or local model scripts.
    with torch.device("meta"):
        return Krea2Transformer2DModel()


class TextFusion(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.text_fusion = architecture.text_fusion
        self.txt_in = architecture.txt_in

    def forward(self, layers):
        return self.txt_in(self.text_fusion(layers))


def load_fusion(part, device, dtype, *, low_vram=False):
    return assign(TextFusion(_structure()), part, "transformer", device=device, dtype=dtype,
                  items=_items(part, text=True, device=device, dtype=dtype), fp32_if=_fp32,
                  stream_if=(lambda _: True) if low_vram else None)


def _coordinates(tokens, height, width, device):
    ids = torch.zeros(tokens + height * width, 3, device=device)
    grid = ids[tokens:].view(height, width, 3)
    grid[..., 1] = torch.arange(height, device=device)[:, None]
    grid[..., 2] = torch.arange(width, device=device)
    return ids


class KreaDiT(nn.Module):
    """Train the single-stream blocks using pre-fused, variable-length conditioning."""

    def __init__(self, architecture):
        super().__init__()
        self.img_in = architecture.img_in
        self.time_embed = architecture.time_embed
        self.time_mod_proj = architecture.time_mod_proj
        self.rotary_emb = architecture.rotary_emb
        self.transformer_blocks = architecture.transformer_blocks
        self.final_layer = architecture.final_layer
        self.gradient_checkpointing = True
        self.pin_checkpoints = True
        self.activation_offload = False
        self.split_checkpoint = False
        self.preserve_rng = False
        self.first_adapted = 0
        self.retained_attention_blocks = 0
        self._grid = None
        self.fast_blocks = None

    def _angles(self, tokens, height, width, device):
        # Keep just the last grid. A repeated training bucket or a long preview
        # reuses both rotary tables without growing memory with dataset diversity.
        shape = tokens, height, width, device
        if self._grid is None or self._grid[0] != shape:
            # A preview may run before training. Never retain inference-mode
            # tensors as constants in a later differentiable forward pass.
            with torch.inference_mode(False), torch.no_grad():
                angles = self.rotary_emb(_coordinates(*shape))
            self._grid = shape, angles
        return self._grid[1]

    def forward(self, latent, timestep, context, *, context_mask=None, skip_layer=-1, preview_cache=None):
        if (latent.ndim != 4 or context.ndim != 3 or latent.size(0) != context.size(0)
                or timestep.numel() != latent.size(0) or not context.size(1)
                or latent.size(1) != self.img_in.in_features or context.size(-1) != self.img_in.out_features
                or context_mask is not None and context_mask.shape != context.shape[:2]):
            raise UserError("Krea 2 输入形状与图文编码不兼容")
        if skip_layer != -1:
            raise UserError("Krea 2 不支持采样时跳过某层")
        b, c, h, w = latent.shape
        length = context.shape[1]
        dtype = self.img_in.weight.dtype
        image = self.img_in(latent.flatten(2).transpose(1, 2).to(dtype))
        sequence = torch.cat((context.to(dtype), image), dim=1)
        time = self.time_embed(timestep.reshape(b).float() / 1000, dtype=dtype)
        mod = self.time_mod_proj(F.gelu(time, approximate="tanh"))
        angles = self._angles(length, h, w, latent.device)
        mask = None
        if context_mask is not None:
            mask = F.pad(context_mask[:, None, None, :], (0, h * w), value=True)
        fast = self.fast_blocks and self.training and torch.is_grad_enabled()
        if fast:
            from . import fused
        for index, block in enumerate(self.transformer_blocks):
            use_fast = fast and fused.eligible(block, sequence, mod, angles)
            down = block.ff.down if use_fast else None
            if use_fast:
                block = partial(fused.forward, block, self.fast_blocks)
            if not (self.gradient_checkpointing and torch.is_grad_enabled() and index >= self.first_adapted):
                sequence = block(sequence, mod, angles, mask)
                continue
            # Only checkpoint inputs move to CPU, not the autograd state of the block.
            offload = self.activation_offload and sequence.is_cuda
            with torch.autograd.graph.save_on_cpu(pin_memory=self.pin_checkpoints) if offload else nullcontext():
                if use_fast and offload and self.split_checkpoint:
                    sequence = block(sequence, mod, angles, mask, split_rng=self.preserve_rng)
                    continue
                retain = index < self.first_adapted + self.retained_attention_blocks
                # Only the LP fast path exposes the attention boundary. Keep
                # full selective dispatch for the unmodified Diffusers block.
                policy = retain_joint_attention if use_fast else retain_attention
                options = {"context_fn": policy} if retain else {}
                sequence = checkpoint_residual(
                    block, sequence, mod, angles, mask, down=None if offload else down,
                    addcmul=False, preserve_rng_state=self.preserve_rng, **options,
                )
        image = self.final_layer(sequence[:, length:], time)
        return image.transpose(1, 2).reshape(b, c, h, w)


def load_dit(part, device, dtype, offloaded, storage, *, accelerate_compression=False, low_vram=False, encoder=None):
    model = KreaDiT(_structure())
    if not 0 <= offloaded <= len(model.transformer_blocks):
        raise UserError("Krea 2 的 runtime.offload_blocks 超出主块数量")
    cpu = tuple(projection(i, p) + ".weight" for i in range(offloaded) for p in PATHS)
    return assign(model, part, "transformer", device=device, dtype=dtype, storage=storage,
                  items=_items(part, text=False, device=device, dtype=dtype, on_cpu=cpu,
                               compress=storage in COMPRESSED_STORAGE),
                  on_cpu=cpu, quantize_if=_is_block_projection,
                  fp32_if=_fp32, accelerate_compression=accelerate_compression, encoder=encoder,
                  stream_if=stage_conditioning if low_vram else None)
