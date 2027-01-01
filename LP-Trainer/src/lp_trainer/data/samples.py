"""Input manifests use content, never timestamps alone, for data identity."""

import hashlib
import math
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from ..components import registry
from ..files import UserError, fingerprint, sha256
from .layout import load_tags, tags_prompt, to_layout

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def bucket(width: int, height: int, resolution: int, buckets: bool, *, stride: int):
    # Crop inward to a multiple of the VAE's effective stride. Never upscale.
    if min(width, height) < stride:
        raise UserError(f"图像过小 {width}×{height}")
    if not buckets:
        side = min(width, height, resolution) // stride * stride
        return side, side
    scale = min(1.0, resolution / math.sqrt(width * height))
    w = max(stride, int(width * scale) // stride * stride)
    h = max(stride, int(height * scale) // stride * stride)
    if w * h > resolution**2 or max(w, h) > 4 * resolution:
        raise UserError(f"图像宽高比过大 {width}×{height}")
    return w, h


def crop_box(width, height, w, h):
    if width * h >= height * w:
        cw, ch = round(height * w / h), height
    else:
        cw, ch = width, round(width * h / w)
    x, y = (width - cw) // 2, (height - ch) // 2
    return [x, y, x + cw, y + ch]


def _subsets(data):
    return [{**data, **s} for s in data["subsets"]] or [data]


def _pairs(subset):
    directory = Path(subset["directory"])
    images, captions = {}, {}
    fixed = subset["caption_format"] == "fixed"
    extension = subset["caption_extension"]
    folders = [directory]
    while folders:
        for path in folders.pop().iterdir():
            if path.is_dir():
                if subset["recursive"] and not (path.is_symlink() or path.is_junction()):
                    folders.append(path)
                continue
            suffix = path.suffix.lower()
            if suffix not in IMAGES and (fixed or suffix != extension):
                continue
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(directory):
                raise UserError(f"数据集只接受本目录中的文件 {path}")
            group = captions if suffix == extension else images
            stem = path.relative_to(directory).with_suffix("").as_posix().casefold()
            if stem in group:
                raise UserError(f"同名数据文件冲突 {group[stem]} 和 {path}")
            group[stem] = path
    if not images:
        raise UserError(f"数据集内没有可用图片 {directory}")
    for key, path in sorted(images.items()):
        if not fixed and key not in captions:
            raise UserError(f"图片缺少同名 {extension} 字幕 {path}")
        yield path, captions.get(key)


def count_pairs(subset):
    """Reuse the training file rules without loading captions or decoding images."""
    return sum(1 for _ in _pairs(subset))


def _bad_constant(value):
    raise ValueError(f"非法 JSON 数值 {value}")


def _json_number(value):
    number = float(value)
    if not math.isfinite(number):
        return _bad_constant(value)
    return number


def _layout_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("重复的布局字段")
    return result


def _prompt(subset, file, tags, content):
    import json

    mode = subset["caption_format"]
    try:
        text = content.decode("utf-8-sig") if file else subset["fixed_caption"]
    except UnicodeDecodeError as exc:
        raise UserError(f"字幕需要使用 UTF-8 编码 {file}") from exc
    text = text.strip()
    if not text or "\0" in text:
        raise UserError(f"字幕为空或含非法字符 {file}")
    if mode == "layout_json":
        if text.startswith("{"):
            try:
                layout = json.loads(text, parse_constant=_bad_constant, parse_float=_json_number,
                                    object_pairs_hook=_layout_object)
                # Reject unpaired Unicode surrogates before hashing or tokenization.
                json.dumps(layout, ensure_ascii=False).encode("utf8")
            except (ValueError, RecursionError) as exc:
                raise UserError(f"布局 JSON 解析失败 {file}") from exc
            if (not isinstance(layout.get("summary"), dict)
                    or not isinstance(layout.get("items", []), list)
                    or not all(isinstance(item, dict) for item in layout.get("items", []))):
                raise UserError(f"布局 JSON 缺少有效的 summary 或 items {file}")
            return text
        if tags is None:
            raise UserError(f"请为标签转布局提供 data.tag_csv 或使用现成布局 JSON {file}")
        return to_layout(text, tags)
    if mode == "tags":
        text = tags_prompt(text, tags)
    return (subset["prefix"] + text + subset["suffix"]).strip()


def _image_bytes(path, expected=None):
    # Decode exactly the bytes that were hashed. A replacement between preflight
    # and VAE encoding must not be published under the previous image's key.
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise UserError(f"编码前图片内容发生变化 {path}")
    return BytesIO(raw), digest


def tag_digest(data):
    return sha256(Path(data["tag_csv"])) if data["tag_csv"] else ""


def scan(data, *, stride=None, check=None):
    if stride is None:
        stride = registry.REGISTRY.default.stride
    tags = load_tags(Path(data["tag_csv"])) if data["tag_csv"] else None
    samples, seen = [], set()
    for subset in _subsets(data):
        root = Path(subset["directory"])
        for image, caption in _pairs(subset):
            if check and len(seen) % 16 == 0:
                check()
            if image in seen:
                raise UserError(f"重叠子集重复收录图片 {image}")
            seen.add(image)
            content = b""
            if caption:
                if caption.stat().st_size > 2**20:
                    raise UserError(f"字幕文件超过 1 MiB {caption}")
                content = caption.read_bytes()
            prompt = _prompt(subset, caption, tags, content)
            try:
                stream, image_hash = _image_bytes(image)
                with stream, Image.open(stream) as src:
                    if getattr(src, "n_frames", 1) != 1:
                        raise UserError(f"数据集不支持动画 {image}")
                    im = ImageOps.exif_transpose(src)
                    size = im.size
                    w, h = bucket(*size, data["resolution"], data["buckets"], stride=stride)
                    crop = crop_box(*size, w, h)
                    if subset["alpha_mask"]:
                        if ("A" not in im.getbands() and "transparency" not in im.info
                                or not im.convert("RGBA").getchannel("A").crop(crop).getbbox()):
                            raise UserError(f"缺少有效的透明度蒙版 {image}")
            except OSError as exc:
                raise UserError(f"无法解码图片 {image}，{exc}") from exc
            sample = {"directory": str(root), "image": image.relative_to(root).as_posix(),
                      "caption": caption.relative_to(root).as_posix() if caption else "",
                      "image_hash": image_hash, "caption_hash": hashlib.sha256(content).hexdigest() if caption else "",
                      "size": list(size), "bucket": [w, h], "crop": crop, "prompt": prompt,
                      "weight": subset["weight"], "repeats": subset["repeats"],
                      "alpha_mask": subset["alpha_mask"], "flip": False}
            if subset.get("validation_only"):
                sample["validation"] = True
            samples.append(sample)
            if subset["flip"] and not sample.get("validation"):
                samples.append({**sample, "flip": True})
    from .holdout import partition
    return partition(samples, data)


def manifest_digest(manifest):
    return fingerprint([manifest["samples"], manifest["conditions"], manifest["tag_csv"]])


def measure_captions(component, config, parts, samples, *, report=False, check=None):
    """Plan all text inputs once, keeping previews outside the training budget."""
    from ..plan import uses_tokens

    prompts = {"empty": ""} if config["data"]["caption_dropout"] else {}
    prompts.update(component.preview_prompts(config["sample"]))
    conditions = {label: {"image": f"sample/{label}", "caption": f"sample/{label}", "prompt": text}
                  for label, text in prompts.items()}
    bind = (component.requires_token_lengths or uses_tokens(config.get("training", {}))
            or config["runtime"].get("text_encoder_batch_size", 1) > 1)
    stats = None
    # Check an explicit ceiling before GPU work, including independent preview
    # prompts. Keep legacy single-tokenizer manifests and cache keys unchanged.
    limited = bool(config["data"].get("max_tokens", 0))
    if report or limited or component.requires_token_lengths or (bind and any("text_tokens" not in s for s in samples)):
        options = {"conditions": conditions} if component.requires_token_lengths or limited else {}
        stats = component.measure_tokens(config, parts, samples, bind=bind, check=check, **options)
    return stats, conditions


def build_manifest(config, parts, samples=None, *, scanned_tags=None, conditions=None):
    component = registry.for_config(config)
    data = config["data"]
    if scanned_tags is None:
        scanned_tags = tag_digest(data)
    samples = ([dict(row) for row in samples] if samples is not None
               else scan(data, stride=component.stride))
    if conditions is None:
        _, conditions = measure_captions(component, config, parts, samples)
    keys = component.cache_keys(config, parts)
    csv_hash = tag_digest(data)
    if csv_hash != scanned_tags:
        raise UserError("扫描期间标签分类表已变化，请重新准备任务")

    def key(prompt):
        return fingerprint([*keys.text, prompt])

    for s in samples:
        geometry = [s["image_hash"], s["crop"], s["bucket"], s["flip"]]
        s["latents"] = fingerprint([*keys.latents, *geometry, s["alpha_mask"]])
        s["text"] = key(s["prompt"])
        if s["alpha_mask"]:
            s["mask"] = fingerprint([*keys.mask, *geometry])
    conditions = {label: {**row, "text": key(row["prompt"])} for label, row in conditions.items()}
    from .encoding_plan import bind_batches
    bind_batches(config, samples, conditions)
    manifest = {"samples": samples, "conditions": conditions, "tag_csv": csv_hash}
    manifest["digest"] = manifest_digest(manifest)
    return manifest


def check_data(data, manifest):
    current = [(image, caption) for subset in _subsets(data) for image, caption in _pairs(subset)]
    expected = [s for s in manifest["samples"] if not s["flip"]]
    if len(current) != len(expected):
        raise UserError("准备后图片或字幕列表发生变化")
    if data["tag_csv"] and sha256(Path(data["tag_csv"])) != manifest["tag_csv"]:
        raise UserError("标签分类表已变化")
    for pair, s in zip(current, expected, strict=True):
        for kind, file in zip(("image", "caption"), pair, strict=True):
            if file is None and not s[kind]:
                continue
            if file != Path(s["directory"]) / s[kind]:
                raise UserError("准备后图片或字幕列表发生变化")
            if sha256(file) != s[kind + "_hash"]:
                raise UserError(f"准备后输入内容发生变化 {file}")


def _crop(sample):
    stream, _ = _image_bytes(Path(sample["directory"]) / sample["image"], sample["image_hash"])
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


def read_mask(sample, *, stride=None):
    import numpy as np
    import torch

    if stride is None:
        stride = registry.REGISTRY.default.stride
    w, h = sample["bucket"]
    alpha = _crop(sample).convert("RGBA").getchannel("A").convert("F")
    alpha = alpha.resize((w // stride, h // stride), Image.Resampling.BOX)
    mask = torch.from_numpy(np.array(alpha, dtype=np.float32, copy=True)).div_(255)
    if not mask.any():
        raise UserError(f"透明度蒙版缩放后为空 {sample['image']}")
    return mask.unsqueeze(0)
