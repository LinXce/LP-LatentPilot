"""Single-frame Qwen-Image VAE. Preserve Wan's spatial math without video caches."""

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from ..data.samples import read_pixels
from ..files import UserError
from .qwen_vae_spec import cache_precision


class _SpatialConv(nn.Module):
    """At frame zero every causal tap before the last multiplies a padded zero."""

    def __init__(self, conv):
        super().__init__()
        # Retain only the useful slice before copying the VAE to the device.
        self.register_buffer("weight", conv.weight.detach()[:, :, -1].contiguous())
        self.register_buffer("bias", conv.bias.detach())
        self.padding = conv.kernel_size[-1] // 2

    def forward(self, x):
        if x.ndim != 5 or x.size(2) != 1:
            raise UserError("Qwen-Image VAE 仅支持单帧图像")
        return F.conv2d(x.squeeze(2), self.weight, self.bias, padding=self.padding).unsqueeze(2)


class _OneFrame(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        for name, conv in list(model.named_modules()):
            if not isinstance(conv, nn.Conv3d):
                continue
            if name.endswith("time_conv"):
                # Temporal up/down sampling is bypassed on the first frame.
                model.set_submodule(name, nn.Identity(), strict=True)
                continue
            if conv.stride != (1, 1, 1) or conv.kernel_size not in {(1, 1, 1), (3, 3, 3)}:
                raise UserError(f"Qwen-Image VAE 不兼容的卷积层 {name}")
            model.set_submodule(name, _SpatialConv(conv), strict=True)

    def forward(self, x, **kwargs):
        # Diffusers' tiled and ordinary paths both provide mutable video
        # caches. Avoid all per-layer copies of the only frame.
        return self.model(x)


class Images:
    def __init__(self, parts, cfg, device, emit):
        from diffusers import AutoencoderKLWan
        from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

        self.device = device
        self.dtype = torch.bfloat16 if cache_precision(cfg, device.type) == "bf16" else torch.float32
        with torch.device("meta"):
            vae = AutoencoderKLWan()
        raw = {}
        for filename in parts["vae"]["shards"]:
            with safe_open(filename, framework="pt", device="cpu") as state:
                raw.update({k.removeprefix("first_stage_model."): state.get_tensor(k) for k in state.keys()})
        if "conv1.weight" in raw:
            raw = convert_wan_vae_to_diffusers(raw)
        vae.load_state_dict(raw, assign=True, strict=True)
        self.vae = vae.eval().requires_grad_(False)
        if cfg["runtime"]["vae_tiling"]:
            vae.enable_tiling(tile_sample_min_height=512, tile_sample_min_width=512,
                              tile_sample_stride_height=384, tile_sample_stride_width=384)
        self.mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1)

    def _activate(self, name, projection):
        # A cache worker needs only the encoder; a preview needs only the decoder.
        if isinstance(getattr(self.vae, name), _OneFrame):
            return
        active = _OneFrame(getattr(self.vae, name)).eval()
        setattr(self.vae, name, active.to(device=self.device, dtype=self.dtype))
        getattr(self.vae, projection).to(device=self.device, dtype=self.dtype)

    @staticmethod
    def batch_key(sample):
        return tuple(sample["bucket"])

    def __call__(self, sample):
        return self.batch([sample])[0]

    @torch.inference_mode()
    def batch(self, samples):
        self._activate("encoder", "quant_conv")
        pixels = {}
        for row in samples:
            if id(row) not in pixels:
                pixels[id(row)] = read_pixels(row)
        x = torch.cat([pixels[id(row)] for row in samples]).to(self.device, self.dtype)
        z = self.vae.encode(x.unsqueeze(2)).latent_dist.mode().squeeze(2).float()
        normalized = (z - self.mean) / self.std
        # VAE stride 8 followed by 2x2 model patching, in (channel, dy, dx) order.
        return F.pixel_unshuffle(normalized, 2).contiguous().cpu().unbind(0)

    @torch.inference_mode()
    def decode(self, latent):
        self._activate("decoder", "post_quant_conv")
        z = F.pixel_shuffle(latent.to(self.device, torch.float32), 2) * self.std + self.mean
        rgb = self.vae.decode(z.unsqueeze(2).to(self.dtype), return_dict=False)[0][0, :, 0].float()
        if not torch.isfinite(rgb).all():
            raise UserError("Qwen-Image VAE 解码结果含非有限值")
        return ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu()
