"""External loss regions follow the exact image geometry, without touching VAE inputs."""

from pathlib import Path

from PIL import Image, ImageOps

from ..files import UserError, sha256
from .pixels import image_bytes


def index(subset, check=None):
    if not subset.get("mask_directory"):
        return {}
    root = Path(subset["mask_directory"])
    pending = [root]
    paths = {}
    while pending:
        if check:
            check()
        for path in pending.pop().iterdir():
            if path.is_symlink() or path.is_junction():
                continue
            if path.is_dir():
                if subset["recursive"]:
                    pending.append(path)
            elif path.suffix.lower() == ".png" and path.is_file() and path.resolve().is_relative_to(root):
                name = path.relative_to(root).as_posix().casefold()
                if name in paths:
                    raise UserError(f"同名蒙版冲突 {path}")
                paths[name] = path
    return paths


def match(paths, name):
    relative = Path(name).with_suffix(".png").as_posix()
    path = paths.get(relative.casefold())
    if path is None:
        raise UserError(f"图片 {name} 缺少同名独立蒙版 {relative}")
    return path


def check_variants(sample, channel, label, path):
    """Do not reject a training-only crop until the validation split is known."""
    for (w, h), box in sample.get("_smaller", ()):
        if box != sample["crop"] and not channel.crop(box).getbbox():
            sample["_crop_error"] = f"{label}在 {w}×{h} 裁切范围内没有有效区域 {path}"
            break


def _open(path, size, crop, invert, expected=None, *, sample=None):
    try:
        stream, digest = image_bytes(path, expected)
        with stream, Image.open(stream) as source:
            if source.format != "PNG" or getattr(source, "n_frames", 1) != 1:
                raise UserError(f"独立蒙版需要单帧 PNG {path}")
            image = ImageOps.exif_transpose(source)
            if image.size != tuple(size):
                raise UserError(f"独立蒙版尺寸 {image.width}×{image.height} 与原图 {size[0]}×{size[1]} 不一致 {path}")
            if ("A" in image.getbands() or "transparency" in image.info) and (
                    image.convert("RGBA").getchannel("A").getextrema()[0] < 255):
                raise UserError(f"请把蒙版透明度另存为黑白灰度图 {path}")
            if image.mode.startswith("I"):
                raise UserError(f"请将高位深蒙版另存为 8 位灰度图 {path}")
            gray = image.convert("L")
            if invert:
                gray = ImageOps.invert(gray)
            region = gray.crop(crop)
            if sample is not None:
                check_variants(sample, gray, "独立蒙版", path)
    except OSError as exc:
        raise UserError(f"无法解码独立蒙版 {path}，{exc}") from exc
    if not region.getbbox():
        raise UserError(f"独立蒙版在裁切范围内没有有效区域，请检查黑白方向 {path}")
    return region, digest


def attach(sample, subset, paths):
    if subset.get("mask_directory"):
        path = match(paths, sample["image"])
        invert = subset.get("mask_invert", False)
        _, digest = _open(path, sample["size"], sample["crop"], invert, sample=sample)
        sample["external_mask"] = {"path": str(path), "digest": digest, "invert": invert}
    if subset.get("mask_floor"):
        sample["mask_floor"] = subset["mask_floor"]


def verify(sample, paths):
    path = match(paths, sample["image"])
    meta = sample["external_mask"]
    if str(path) != meta["path"] or sha256(path) != meta["digest"]:
        raise UserError(f"准备后独立蒙版发生变化 {path}")


def cropped(sample):
    meta = sample["external_mask"]
    region, _ = _open(Path(meta["path"]), sample["size"], sample["crop"], meta["invert"], meta["digest"])
    return ImageOps.mirror(region) if sample["flip"] else region
