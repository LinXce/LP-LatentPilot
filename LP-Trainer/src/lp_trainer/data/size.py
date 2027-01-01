"""Resolve reference sides and MP limits into distinct, model-aligned training shapes."""

import math

from ..files import UserError

PIXELS_PER_MP = 1_000_000
SIZE_FIELDS = ("data.resolution", "data.megapixels", "data.resolutions")


def active_size(fields):
    keys = [key for key in SIZE_FIELDS if key in fields]
    if len(keys) > 1:
        raise UserError(" 与 ".join(keys[::-1]) + " 只能设置一个，请选择分辨率、MP 或多分辨率")
    return keys[0] if keys else SIZE_FIELDS[0]


def resolutions(values, stride):
    if not values:
        raise UserError("data.resolutions 请至少填写一档分辨率，例如 512、768、1024")
    for i, side in enumerate(values, 1):
        if type(side) is not int or not 64 <= side <= 2048 or side % stride:
            raise UserError(f"data.resolutions 第 {i} 项应为 64～2048 之间的整数，且为 {stride} 的倍数")
    return sorted(set(values))


def mp_pixels(value):
    """One pixel is the smallest representable increment. Never round down via a side."""
    pixels = round(value * PIXELS_PER_MP)
    if pixels / PIXELS_PER_MP != value:
        raise UserError("data.megapixels 最多保留 6 位小数（最小单位为 1 像素）")
    return pixels


def pixel_limit(data):
    if "megapixels" in data:
        return mp_pixels(data["megapixels"])
    if "resolutions" in data:
        return max(data["resolutions"]) ** 2
    return data["resolution"] ** 2


def pixel_limits(data):
    if "resolutions" in data:
        return tuple(side ** 2 for side in sorted(set(data["resolutions"]), reverse=True))
    return (pixel_limit(data),)


def bucket_stride(data, stride):
    """Square crops still use the model stride, independent of the optional bucket grid."""
    step = data.get("bucket_step", 0) if data["buckets"] else 0
    if step and (step % stride or step < stride or step ** 2 > min(pixel_limits(data))):
        raise UserError(f"data.bucket_step 须为 {stride} 的倍数且不大于最小档边长，设为 0 跟随底模")
    return step or stride


def image_buckets(width, height, data, stride, *, name=None):
    """Largest first for validation. Merge only equal shapes of the same original."""
    step = bucket_stride(data, stride)
    if step > stride and min(width, height) < step:
        source = name or f"{width}×{height}"
        raise UserError(f"data.bucket_step 分桶步长 {step} 大于原图短边 {min(width, height)}，请减小步长或设为 0。图片 {source}")
    return list(dict.fromkeys(pixel_bucket(width, height, pixels=limit, buckets=data["buckets"],
                                           stride=step, coarse=step > stride)
                              for limit in pixel_limits(data)))


def pixel_bucket(width: int, height: int, *, pixels: int, buckets: bool, stride: int, coarse=False):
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
    if max(w, h) ** 2 > 16 * pixels:
        raise UserError(f"图像宽高比过大 {width}×{height}")
    if coarse and w * h > pixels:
        # The short edge rounded up to one grid cell. Trim the long edge to
        # the remaining whole cells, keeping legacy model-stride crops intact.
        longest = pixels // (stride * stride) * stride
        w, h = min(w, longest), min(h, longest)
    if w * h > pixels:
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
