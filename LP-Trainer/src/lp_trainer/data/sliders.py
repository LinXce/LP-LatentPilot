"""Keep a directional pair atomic for shuffling, masking, caching and resume."""

import hashlib
import math
from pathlib import Path

from ..files import UserError, fingerprint, sha256
from .holdout import partition
from .size import bucket_stride, pixel_limits


def text_sample(data, stride):
    # The planner needs a spatial shape, but no pixel or VAE cache is involved.
    step = bucket_stride(data, stride)
    sizes = list(dict.fromkeys(math.isqrt(limit) // step * step for limit in pixel_limits(data)))
    if min(sizes) < stride:
        raise UserError("文本滑块的分辨率过小")
    source = dict(directory="Slider LoRA", image="中性提示词", image_hash=fingerprint(
                      [data[k] for k in ("slider_target", "slider_positive", "slider_negative")]),
                  caption="", caption_hash="", prompt=data["slider_target"],
                  weight=1., repeats=1, alpha_mask=False, flip=False, text_slider=True)
    return [dict(source, bucket=[side, side], **({"scale_variant": True} if i else {}))
            for i, side in enumerate(sizes)]


def direction_prompts(data, sample):
    prompts = [("negative", "负向提示词"), ("positive", "正向提示词")] if sample.get("text_slider") else []
    if data.get("slider_protect"):
        prompts.append(("protect", "滑块保护词"))
    return {"slider_" + key: dict(image=title, caption="", prompt=data["slider_" + key],
                                  bucket=sample["bucket"], flip=False)
            for key, title in prompts}


def _source(data, side):
    return {**data, "directory": data["slider_" + side + "_dir"], "caption_format": "fixed",
            "fixed_caption": data["slider_target"] or "—", "recursive": True, "validation_split": 0.}


def _stem(name):
    return Path(name).with_suffix("").as_posix().casefold()


def _shared_prompt(row, other, default):
    if default:
        return default
    texts = set()
    for item in (row, other):
        root = Path(item["directory"])
        file = (root / item["image"]).with_suffix(".txt")
        if file.is_symlink():
            raise UserError(f"滑块文本标签不能是链接 {file}")
        if not file.exists():
            continue
        if not file.is_file() or not file.resolve().is_relative_to(root) or file.stat().st_size > 2**20:
            raise UserError(f"滑块文本标签须为目录内不超过 1 MiB 的文件 {file}")
        content = file.read_bytes()
        try:
            value = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as exc:
            raise UserError(f"滑块文本标签需要 UTF-8 编码 {file}") from exc
        if "\0" in value:
            raise UserError(f"滑块文本标签含非法字符 {file}")
        item.update(caption=file.relative_to(root).as_posix(), caption_hash=hashlib.sha256(content).hexdigest())
        texts.add(value)
    if len(texts) > 1:
        raise UserError(f"配对图片 {row['image']} 的两份 .txt 不同，请保留一份共用描述或指定中性提示词")
    return next(iter(texts), "")


def scan_pairs(data, stride, check):
    from .samples import expand_sizes, scan_originals

    sides = [{_stem(r["image"]): r for r in scan_originals(_source(data, key), stride=stride, check=check)}
             for key in ("positive", "negative")]
    pos, neg = sides
    if pos.keys() != neg.keys():
        missing = sorted(pos.keys() ^ neg.keys())
        key = missing[0]
        side = "负向" if key in pos else "正向"
        raise UserError(f"Slider LoRA 有 {len(missing)} 张图片未配对，{side}目录缺少 {key}，请核对相对路径和同名文件")
    rows = []
    for i, (key, row) in enumerate(pos.items()):
        if check and i % 32 == 0:
            check()
        other = neg[key]
        if row["size"] != other["size"]:
            raise UserError(f"配对图片 {key} 的尺寸不同 {row['size']} / {other['size']}，请先对齐两张原图")
        if row["image_hash"] == other["image_hash"]:
            raise UserError(f"配对图片 {key} 两端文件完全相同，无法学习方向")
        prompt = _shared_prompt(row, other, data["slider_target"])
        other["prompt"] = prompt
        rows.append({**row, "prompt": prompt, "negative": other})
    rows = partition(rows, data)
    seen = {}
    for row in rows:
        held = row.get("validation", False)
        if held:
            row["negative"]["validation"] = True
        for member in (row, row["negative"]):
            if seen.setdefault(member["image_hash"], held) != held:
                raise UserError("配对后验证集与训练集存在重复图片，请去重或关闭验证集划分")
    return expand_sizes(rows)


def verify_pairs(data, samples):
    """Recheck both directories and optional labels without decoding all images again."""
    from .samples import _pairs

    samples = [row for row in samples if not row.get("scale_variant")]
    for key in ("positive", "negative"):
        files = list(_pairs(_source(data, key)))
        if len(files) != len(samples):
            raise UserError("准备后滑块图片列表发生变化")
        for (path, _), row in zip(files, samples, strict=True):
            item = row if key == "positive" else row["negative"]
            if path != Path(item["directory"]) / item["image"] or sha256(path) != item["image_hash"]:
                raise UserError(f"准备后滑块图片发生变化 {path}")
    if not data["slider_target"]:
        for row in samples:
            copies = [{**r, "caption": "", "caption_hash": ""} for r in (row, row["negative"])]
            prompt = _shared_prompt(*copies, "")
            if prompt != row["prompt"] or any(r["caption_hash"] != old["caption_hash"]
                                              for r, old in zip(copies, (row, row["negative"]), strict=True)):
                raise UserError(f"准备后滑块共用描述发生变化 {row['image']}")


def images(samples):
    if samples and samples[0].get("text_slider"):
        return []
    if samples and "negative" in samples[0]:
        return [member for row in samples for member in (row, row["negative"])]
    return samples


def cache_items(inputs, kind):
    if kind == "text":
        from .caption_variants import texts

        return [*texts(inputs["samples"]), *inputs["conditions"].values()]
    return images(inputs["samples"])
