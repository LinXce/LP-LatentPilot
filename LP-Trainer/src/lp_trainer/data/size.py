"""A size is either an aligned reference side or an exact decimal pixel budget."""

import math

from ..files import UserError

PIXELS_PER_MP = 1_000_000
SIZE_FIELDS = ("data.resolution", "data.megapixels")


def inactive_size(fields):
    if all(key in fields for key in SIZE_FIELDS):
        raise UserError("data.megapixels 与 data.resolution 只能设置一个，请选择 MP 或分辨率")
    return "data.resolution" if "data.megapixels" in fields else "data.megapixels"


def mp_pixels(value):
    """One pixel is the smallest representable increment. Never round down via a side."""
    pixels = round(value * PIXELS_PER_MP)
    if pixels / PIXELS_PER_MP != value:
        raise UserError("data.megapixels 最多保留 6 位小数（最小单位为 1 像素）")
    return pixels


def pixel_limit(data):
    if "megapixels" in data:
        return mp_pixels(data["megapixels"])
    return data["resolution"] ** 2


def pixel_bucket(width: int, height: int, *, pixels: int, buckets: bool, stride: int):
    """Crop inward to the VAE stride without upscaling or exceeding the area."""
    if min(width, height) < stride:
        raise UserError(f"图像过小 {width}×{height}")
    side = math.isqrt(pixels)
    if not buckets:
        edge = min(width, height, side) // stride * stride
        return edge, edge
    if width * height <= pixels:
        scaled_w, scaled_h = width, height
    elif side * side == pixels and side % stride == 0:
        # Preserve the exact boundaries of resolution-based checkpoints, even
        # when an equivalent budget is expressed as MP.
        scale = side / math.sqrt(width * height)
        scaled_w, scaled_h = int(width * scale), int(height * scale)
    else:
        # Scale by the full area. Integer square roots avoid losing an entire
        # stride at boundaries such as 3388 x 4375 -> 880 x 1136 at 1 MP.
        scaled_w = math.isqrt(pixels * width // height)
        scaled_h = math.isqrt(pixels * height // width)
    w = max(stride, scaled_w // stride * stride)
    h = max(stride, scaled_h // stride * stride)
    if w * h > pixels or max(w, h) ** 2 > 16 * pixels:
        raise UserError(f"图像宽高比过大 {width}×{height}")
    return w, h


def normalize_size(data):
    """Keep the digest of old checkpoints for two spellings of the same square limit."""
    if "megapixels" in data:
        pixels = pixel_limit(data)
        side = math.isqrt(pixels)
        if side * side == pixels:
            data.pop("megapixels")
            data["resolution"] = side
