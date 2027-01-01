"""Verified source pixels shared by previews, training masks and VAE encoders."""

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from ..files import UserError


def image_bytes(path, expected=None):
    # Decode exactly the bytes that were hashed. A replacement between preflight
    # and VAE encoding must not be published under the previous image's key.
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise UserError(f"编码前图片内容发生变化 {path}")
    return BytesIO(raw), digest


def _crop(sample):
    stream, _ = image_bytes(Path(sample["directory"]) / sample["image"], sample["image_hash"])
    with stream, Image.open(stream) as source:
        im = ImageOps.exif_transpose(source).crop(sample["crop"])
        return ImageOps.mirror(im) if sample["flip"] else im


def processed_image(sample, *, limit=None):
    """Use the same verified crop, mirroring and mask background for previews and encoding."""
    im = _crop(sample)
    if sample["alpha_mask"]:
        rgba = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", rgba.size, (127, 127, 127)), rgba)
    size = sample["bucket"]
    if limit and max(size) > limit:
        size = [max(1, round(v * limit / max(size))) for v in size]
    return im.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def read_pixels(sample):
    import numpy as np
    import torch

    im = processed_image(sample)
    pixels = torch.from_numpy(np.array(im, dtype=np.float32, copy=True))
    return pixels.permute(2, 0, 1).unsqueeze(0).div_(127.5).sub_(1.0)


def region_image(sample):
    if "external_mask" in sample:
        from .masks import cropped
        return cropped(sample)
    return _crop(sample).convert("RGBA").getchannel("A")


def read_mask(sample, *, stride):
    import numpy as np
    import torch

    w, h = sample["bucket"]
    alpha = region_image(sample).convert("F")
    alpha = alpha.resize((w // stride, h // stride), Image.Resampling.BOX)
    mask = torch.from_numpy(np.array(alpha, dtype=np.float32, copy=True)).div_(255)
    if not mask.any():
        raise UserError(f"蒙版缩放后为空 {sample['image']}")
    if floor := sample.get("mask_floor"):
        mask.mul_(1 - floor).add_(floor)
    return mask.unsqueeze(0)
