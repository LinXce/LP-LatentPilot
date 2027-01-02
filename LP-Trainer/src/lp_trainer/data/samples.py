"""Input manifests use content, never timestamps alone, for data identity."""

import hashlib
from pathlib import Path

from PIL import Image, ImageOps

from ..components import registry
from ..files import UserError, fingerprint, sha256
from ..plan import scheduled_previews
from . import SubsetError, adjustments, arrangement, masks, pixels
from . import captions as sidecars
from .captions import validate_layout as validate_layout
from .layout import load_tags
from .pixels import processed_image as processed_image
from .pixels import read_pixels as read_pixels
from .size import image_buckets, pixel_bucket
from .sliders import direction_prompts, images, scan_pairs, text_sample, verify_pairs

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def bucket(width: int, height: int, resolution: int, buckets: bool, *, stride: int):
    """Reference-side API for callers of the original image helper."""
    return pixel_bucket(width, height, pixels=resolution ** 2, buckets=buckets, stride=stride)


def crop_box(width, height, w, h, position=None):
    if width * h >= height * w:
        cw, ch = round(height * w / h), height
    else:
        cw, ch = width, round(width * h / w)
    position = position or {}
    x = int((width - cw) * position.get("x", .5))
    y = int((height - ch) * position.get("y", .5))
    return [x, y, x + cw, y + ch]


def _subsets(data):
    return [{**data, **s} for s in data["subsets"]] or [data]


def _pairs(subset, positions=None, *, index=0):
    if positions is None:
        positions, _ = adjustments.changes(subset.get("edits", []))
    pending = set(positions)
    directory = Path(subset["directory"])
    images, captions = {}, {}
    suffixes = sidecars.extensions(subset["caption_format"], subset["caption_extension"])
    folders = [directory]
    while folders:
        for path in folders.pop().iterdir():
            if path.is_dir():
                if subset["recursive"] and not (path.is_symlink() or path.is_junction()):
                    folders.append(path)
                continue
            suffix = path.suffix.lower()
            if suffix not in IMAGES and suffix not in suffixes:
                continue
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(directory):
                raise UserError(f"数据集只接受本目录中的文件 {path}")
            if suffix in IMAGES and positions:
                name = path.relative_to(directory).as_posix().casefold()
                pending.discard(name)
                if positions.get(name, {}).get("exclude"):
                    continue
            stem = path.relative_to(directory).with_suffix("").as_posix().casefold()
            if suffix in suffixes:
                captions.setdefault(stem, []).append(path)
            elif stem in images:
                raise UserError(f"同名数据文件冲突 {images[stem]} 和 {path}")
            else:
                images[stem] = path
    if pending:
        raise UserError(f"data.edits 找不到被调整的图片，请重新核对 {sorted(pending)[0]}")
    if not images:
        raise UserError(f"数据集内没有可用图片 {directory}")
    for key, path in sorted(images.items()):
        matches = sidecars.preferred(captions.get(key, ()), suffixes)
        if len(matches) > 1:
            raise UserError(f"同名数据文件冲突 {matches[0]} 和 {matches[1]}")
        if suffixes and not matches:
            raise SubsetError(index, "caption_format", f"图片缺少同名 {' / '.join(suffixes)} 文本标签文件 {path}")
        yield path, matches[0] if matches else None


def count_pairs(subset):
    """Reuse the training file rules without loading captions or decoding images."""
    return sum(1 for _ in _pairs(subset))


def _prompt(subset, file, tags, content, rules=None):
    return sidecars.render(subset, file, tags, content, rules)[1]


def tag_digest(data):
    return sha256(Path(data["tag_csv"])) if data["tag_csv"] else ""


def scan(data, *, stride=None, check=None):
    if stride is None:
        stride = registry.REGISTRY.default.stride
    if data.get("stages"):
        return arrangement.scan(data, stride, check)
    if data.get("slider_mode") == "text":
        return text_sample(data, stride)
    if data.get("slider_mode") == "paired":
        return scan_pairs(data, stride, check)
    from .holdout import partition

    originals = scan_originals(data, stride=stride, check=check)
    return prepare_images(data, partition(originals, data))


def prepare_images(data, originals):
    """Apply alternate sizes and source ratios only after the global holdout is fixed."""
    samples = expand_sizes(originals)
    for row in samples:
        if row.get("validation"):
            row.pop("caption_variants", None)
    return adjustments.allocate(samples, _subsets(data))


def _image_info(image, need_alpha, cache):
    # Only re-use metadata within a single preflight. Masks still need the
    # actual pixels for each crop, and encoding re-checks the original digest.
    if cache is not None and not need_alpha and image in cache:
        return (*cache[image], None)
    try:
        stream, digest = pixels.image_bytes(image)
        with stream, Image.open(stream) as src:
            if getattr(src, "n_frames", 1) != 1:
                raise UserError(f"数据集不支持动画 {image}")
            im = ImageOps.exif_transpose(src)
            alpha = None
            if need_alpha:
                if "A" not in im.getbands() and "transparency" not in im.info:
                    raise UserError(f"缺少有效的透明度蒙版 {image}")
                alpha = im.convert("RGBA").getchannel("A")
            if cache is not None:
                cache[image] = im.size, digest
            return im.size, digest, alpha
    except OSError as exc:
        raise UserError(f"无法解码图片 {image}，{exc}") from exc


def scan_originals(data, *, stride, check=None, metadata=None):
    """Decode once. Keep alternative crops on the original until after splitting and pairing."""
    tags = load_tags(Path(data["tag_csv"])) if data["tag_csv"] else None
    samples, seen = [], set()
    subsets = _subsets(data)
    for index, subset in enumerate(subsets):
        root = Path(subset["directory"])
        cache = metadata.get(root) if metadata is not None else None
        positions, rules = adjustments.changes(subset.get("edits", []))
        regions = masks.index(subset, check)
        for image, caption in _pairs(subset, positions, index=index):
            if check and len(seen) % 16 == 0:
                check()
            if image in seen:
                raise UserError(f"多个目录重复收录图片 {image}")
            seen.add(image)
            content = b""
            if caption:
                if caption.stat().st_size > 2**20:
                    raise SubsetError(index, "caption_format", f"文本标签文件超过 1 MiB {caption}")
                content = caption.read_bytes()
            try:
                mode, prompt = sidecars.render(subset, caption, tags, content, rules)
            except UserError as exc:
                raise SubsetError(index, "caption_format", str(exc)) from exc
            name = image.relative_to(root).as_posix()
            size, image_hash, alpha = _image_info(image, subset["alpha_mask"], cache)
            position = positions.get(name.casefold())
            shapes = [(list(shape), crop_box(*size, *shape, position))
                      for shape in image_buckets(*size, data, stride, name=name)]
            bucket_size, crop = shapes[0]
            if alpha is not None and not alpha.crop(crop).getbbox():
                raise UserError(f"缺少有效的透明度蒙版 {image}")
            sample = {"directory": str(root), "image": name,
                      "caption": caption.relative_to(root).as_posix() if caption else "",
                      "image_hash": image_hash, "caption_hash": hashlib.sha256(content).hexdigest() if caption else "",
                      "size": list(size), "bucket": bucket_size, "crop": crop, "prompt": prompt,
                      "weight": subset["weight"], "repeats": subset["repeats"],
                      "alpha_mask": subset["alpha_mask"], "flip": False}
            if subset["caption_format"] == "auto":
                sample["caption_mode"] = mode
            if isinstance(prompt, list):
                sample["prompt"] = prompt[0]
                if len(prompt) > 1:
                    sample["caption_variants"] = [
                        dict(prompt=p, image=sample["image"], caption=sample["caption"]) for p in prompt[1:]]
            if len(shapes) > 1 and not subset.get("validation_only"):
                sample["_smaller"] = shapes[1:]
                if subset["alpha_mask"]:
                    masks.check_variants(sample, alpha, "透明度蒙版", image)
            masks.attach(sample, subset, regions)
            if subset.get("regularization", "off") != "off":
                sample["regularization"] = subset["regularization"]
            if subset.get("validation_only"):
                sample["validation"] = True
            samples.append(sample)
            if subset["flip"] and not sample.get("validation"):
                samples.append({**sample, "flip": True})
    return samples


def expand_sizes(originals):
    """Keep paired slider inputs aligned. Only the largest unflipped row counts as a file."""
    samples = []
    for row in originals:
        smaller = row.pop("_smaller", ())
        other = row.get("negative")
        if other:
            other.pop("_smaller", None)
        for member in (row, other) if other else (row,):
            error = member.pop("_crop_error", None)
            if error and not row.get("validation"):
                raise UserError(error)
        samples.append(row)
        if row.get("validation"):
            continue
        for shape, crop in smaller:
            geometry = dict(bucket=shape, crop=crop, scale_variant=True)
            variant = {**row, **geometry}
            if other:
                variant["negative"] = {**other, **geometry}
            samples.append(variant)
    return samples


def manifest_digest(manifest):
    return fingerprint([manifest["samples"], manifest["conditions"], manifest["tag_csv"]])


def measure_captions(component, config, parts, samples, *, report=False, check=None):
    """Plan all text inputs once, keeping previews outside the training budget."""
    from ..plan import uses_tokens

    prompts = {"empty": ""} if config["data"]["caption_dropout"] else {}
    if scheduled_previews(config["sample"]):
        prompts.update(component.preview_prompts(config["sample"]))
    conditions = {label: {"image": f"sample/{label}", "caption": f"sample/{label}", "prompt": text}
                  for label, text in prompts.items()}
    directions = direction_prompts(config["data"], samples[0]) if samples else {}
    bind = (component.requires_token_lengths or uses_tokens(config.get("training", {}))
            or config["runtime"].get("text_encoder_batch_size", 1) > 1)
    stats = None
    # Check an explicit ceiling before GPU work, including independent preview
    # prompts. Keep legacy single-tokenizer manifests and cache keys unchanged.
    limited = bool(config["data"].get("max_tokens", 0))
    if report or limited or component.requires_token_lengths or (bind and any("text_tokens" not in s for s in samples)):
        options = {"conditions": conditions} if component.requires_token_lengths or limited else {}
        measured = [*samples, *directions.values()] if directions else samples
        stats = component.measure_tokens(config, parts, measured, bind=bind, check=check, **options)
        if directions and bind:
            # Each paired bucket can be evaluated with the same protection prompt.
            longest = max(s["budget_text"] for s in directions.values())
            for row in samples:
                row["budget_text"] = max(row["budget_text"], longest)
    conditions.update(directions)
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
        s["text"] = key(s["prompt"])
        if variants := s.get("caption_variants"):
            s["caption_variants"] = [dict(v, text=key(v["prompt"])) for v in variants]
        if "negative" in s:
            s["negative"] = dict(s["negative"])
    for s in images(samples):
        geometry = [s["image_hash"], s["crop"], s["bucket"], s["flip"]]
        s["latents"] = fingerprint([*keys.latents, *geometry, s["alpha_mask"]])
        if meta := s.get("external_mask"):
            s["mask"] = fingerprint([*keys.mask, "external-v1", meta["digest"], meta["invert"],
                                     s.get("mask_floor", 0.), *geometry[1:]])
        elif s["alpha_mask"]:
            options = [s["mask_floor"]] if s.get("mask_floor") else []
            s["mask"] = fingerprint([*keys.mask, *geometry, *options])
    conditions = {label: {**row, "text": key(row["prompt"])} for label, row in conditions.items()}
    from .encoding_plan import bind_batches
    bind_batches(config, samples, conditions)
    manifest = {"samples": samples, "conditions": conditions, "tag_csv": csv_hash}
    manifest["digest"] = manifest_digest(manifest)
    return manifest


def check_data(data, manifest, *, verified=None):
    if stages := data.get("stages"):
        verified = {}
        parts = arrangement.groups(manifest["samples"])
        for stage in stages:
            end, rows = next(parts, (None, None))
            unit = arrangement.endpoint(stage)
            if end != stage[unit] or bool(rows[0].get("data_by_epoch")) != (unit == "end_epoch"):
                raise UserError("准备后数据集排布发生变化")
            check_data(arrangement.view(data, stage), {**manifest, "samples": rows}, verified=verified)
        if next(parts, None) is not None:
            raise UserError("准备后数据集排布发生变化")
        return
    if data.get("slider_mode") == "text":
        return
    if data.get("slider_mode") == "paired":
        return verify_pairs(data, manifest["samples"])
    subsets = _subsets(data)
    regions = {s["directory"]: masks.index(s) for s in subsets if s.get("mask_directory")}
    current = [(image, caption) for subset in subsets for image, caption in _pairs(subset)]
    expected = [s for s in manifest["samples"] if not s["flip"] and not s.get("scale_variant")]
    if len(current) != len(expected):
        raise UserError("准备后图片或文本标签列表发生变化")
    if data["tag_csv"] and sha256(Path(data["tag_csv"])) != manifest["tag_csv"]:
        raise UserError("标签分类表已变化")
    for pair, s in zip(current, expected, strict=True):
        if s["directory"] in regions or "external_mask" in s:
            masks.verify(s, regions.get(s["directory"], {}))
        for kind, file in zip(("image", "caption"), pair, strict=True):
            if file is None and not s[kind]:
                continue
            if file != Path(s["directory"]) / s[kind]:
                raise UserError("准备后图片或文本标签列表发生变化")
            digest = verified.get(file) if verified is not None else None
            if digest is None:
                digest = sha256(file)
                if verified is not None:
                    verified[file] = digest
            if digest != s[kind + "_hash"]:
                raise UserError(f"准备后输入内容发生变化 {file}")


def read_mask(sample, *, stride=None):
    if stride is None:
        stride = registry.REGISTRY.default.stride
    return pixels.read_mask(sample, stride=stride)
