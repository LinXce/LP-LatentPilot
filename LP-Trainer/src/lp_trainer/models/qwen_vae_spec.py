"""Shared torch-free contract for the 16-channel Qwen-Image VAE."""

from importlib.metadata import version

from ..data.encoding_plan import vae_device
from ..files import UserError


def cache_precision(cfg, device):
    return cfg["training"]["precision"] if device == "cuda" else "fp32"


def cache_key(cfg, parts):
    runtime = cfg["runtime"]
    device = vae_device(runtime)
    return ("qwen-image-2d-v1", device, cache_precision(cfg, device),
            parts["vae"]["digest"], version("torch"), version("diffusers"), version("pillow"),
            runtime["vae_tiling"], runtime.get("vae_batch_size", 1))


def check_headers(headers):
    observed = {}
    for name, (shape, dtype) in headers.items():
        key = name.removeprefix("first_stage_model.")
        if key in observed or dtype not in {"F32", "F16", "BF16"}:
            raise UserError(f"Qwen-Image VAE 存在重复或非浮点张量 {name}")
        observed[key] = tuple(shape)
    original = "conv1.weight" in observed
    shapes = vae_shapes()
    if not original:
        shapes = {_diffusers_name(k): v for k, v in shapes.items()}
    for key, shape in shapes.items():
        if observed.get(key) != shape:
            raise UserError(f"需要 16 通道 Qwen-Image VAE，缺少或不匹配 {key}")
    if extra := observed.keys() - shapes.keys():
        raise UserError(f"Qwen-Image VAE 含未知张量 {min(extra)}")
    return {"_class_name": "AutoencoderKLQwenImage", "original": original, "latent_channels": 16}


def _diffusers_name(name):
    if name.startswith(("conv1.", "conv2.")):
        return ("quant_conv" if name.startswith("conv1.") else "post_quant_conv") + name[5:]
    if name.startswith("decoder.upsamples."):
        _, _, index, suffix = name.split(".", 3)
        block, slot = divmod(int(index), 4)
        inner = f"resnets.{slot}" if slot < 3 else "upsamplers.0"
        name = f"decoder.up_blocks.{block}.{inner}.{suffix}"
    for source, target in (
        (".conv1.", ".conv_in."), (".head.0.", ".norm_out."), (".head.2.", ".conv_out."),
        (".downsamples.", ".down_blocks."), (".middle.0.", ".mid_block.resnets.0."),
        (".middle.1.", ".mid_block.attentions.0."), (".middle.2.", ".mid_block.resnets.1."),
        (".residual.0.", ".norm1."), (".residual.2.", ".conv1."), (".residual.3.", ".norm2."),
        (".residual.6.", ".conv2."), (".shortcut.", ".conv_shortcut."),
    ):
        name = name.replace(source, target)
    return name


def vae_shapes():
    """Qwen-Image VAE in the original split checkpoint format."""
    shapes = {}

    def conv(name, src, dst, kernel=(3, 3, 3)):
        shapes[name + ".weight"] = (dst, src, *kernel)
        shapes[name + ".bias"] = (dst,)

    def residual(name, src, dst):
        shapes[f"{name}.residual.0.gamma"] = (src, 1, 1, 1)
        shapes[f"{name}.residual.3.gamma"] = (dst, 1, 1, 1)
        conv(name + ".residual.2", src, dst)
        conv(name + ".residual.6", dst, dst)
        if src != dst:
            conv(name + ".shortcut", src, dst, (1, 1, 1))

    conv("conv1", 32, 32, (1, 1, 1))
    conv("conv2", 16, 16, (1, 1, 1))
    for side, src, dst, widths, n in (
        ("encoder", 3, 32, (96, 192, 384, 384), 2),
        ("decoder", 16, 3, (384, 384, 192, 96), 3),
    ):
        down = side == "encoder"
        d = widths[0]
        conv(f"{side}.conv1", src, d)
        for stage, width in enumerate(widths):
            group = "downsamples" if down else "upsamples"
            prefix = f"{side}.{group}."
            offset = stage * (n + 1)
            for j in range(n):
                residual(prefix + str(offset+j), d, width)
                d = width
            if stage < 3:
                name = prefix + str(offset+n)
                if (down and stage) or (not down and stage < 2):
                    conv(name + ".time_conv", d, d if down else 2*d, (3, 1, 1))
                out = d if down else d // 2
                conv(name + ".resample.1", d, out, (3, 3))
                d = out
        shapes[f"{side}.head.0.gamma"] = (d, 1, 1, 1)
        conv(f"{side}.head.2", d, dst)
        residual(f"{side}.middle.0", 384, 384)
        residual(f"{side}.middle.2", 384, 384)
        shapes[f"{side}.middle.1.norm.gamma"] = (384, 1, 1)
        conv(f"{side}.middle.1.proj", 384, 384, (1, 1))
        conv(f"{side}.middle.1.to_qkv", 384, 1152, (1, 1))
    return shapes
