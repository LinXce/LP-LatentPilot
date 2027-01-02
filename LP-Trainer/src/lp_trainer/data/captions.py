"""Shared sidecar matching, format detection and prompt rendering."""

import json
import math
import re
from pathlib import Path

from ..files import UserError
from . import adjustments, caption_variants
from .layout import tags_prompt, to_layout

AUTO_EXTENSIONS = (".txt", ".json", ".caption")


def extensions(mode, extension):
    if mode == "auto":
        return AUTO_EXTENSIONS
    if mode == "fixed":
        return ()
    return (".json" if mode == "variants" else extension,)


def preferred(matches, suffixes):
    """Use the same priority in the gallery, preflight and post-cache input check."""
    if len(matches) <= 1 or len(suffixes) <= 1:
        return matches
    for suffix in suffixes:
        found = [p for p in matches if Path(p).suffix.lower() == suffix]
        if found:
            return found
    return ()


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("非法 JSON 数值")
    return number


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("重复的 JSON 字段")
    return result


def _document(text, file, label):
    try:
        doc = json.loads(text, parse_constant=_finite, parse_float=_finite, object_pairs_hook=_unique)
        # Reject unpaired surrogates before hashing or tokenization.
        json.dumps(doc, ensure_ascii=False).encode("utf8")
        return doc
    except (ValueError, RecursionError) as exc:
        raise UserError(f"{label} JSON 解析失败 {file}") from exc


def _check_layout(doc, file):
    if (not isinstance(doc, dict) or not isinstance(doc.get("summary"), dict)
            or not isinstance(doc.get("items", []), list)
            or not all(isinstance(item, dict) for item in doc.get("items", []))):
        raise UserError(f"布局 JSON 缺少有效的 summary 或 items {file}")


def validate_layout(text, file):
    _check_layout(_document(text, file, "布局"), file)


def _looks_like_tags(text):
    # Only reinterpret short comma-separated lists. Sentences (including Chinese
    # punctuation), weighted prompts and ambiguous single phrases stay verbatim.
    if "," not in text or re.search(r'[.!?;:。！？；：\r\n"“”]', text):
        return False
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) < 2 or any(len(p) > 48 or len(p.split()) > 5 for p in parts):
        return False
    if re.match(r"^(?:a|an|the|this|that|he|she|they|it|there|we|i)\s", parts[0], re.I):
        return False
    return len(parts) >= 3 or any(
        "_" in p or p.startswith("@") or re.match(r"^\d+(?:girls?|boys?|others?)$", p, re.I)
        for p in parts
    )


def detect(text, file):
    """Return a format and the parsed text(s). Never pass unknown JSON as prose."""
    if text.startswith("{") or Path(file).suffix.lower() == ".json" or re.match(r'^\[\s*[{"\[]', text):
        doc = _document(text, file, "文本标签")
        if isinstance(doc, dict) and "summary" in doc:
            _check_layout(doc, file)
            return "layout_json", text
        if isinstance(doc, dict):
            # Some exporters wrap all three lengths in caption, alongside
            # watermark/borders and other metadata that is not a prompt.
            if "caption" in doc:
                doc = doc["caption"]
            if isinstance(doc, dict) and doc.keys() & set(caption_variants.LENGTHS):
                lengths = {k: doc[k] for k in caption_variants.LENGTHS if k in doc}
                return "variants", caption_variants.values(lengths, file)
        raise UserError(f"无法识别文本标签 JSON，请检查 summary 或 long、medium、short 字段 {file}")
    return ("tags" if _looks_like_tags(text) else "text"), text


def render(subset, file, tags, content, rules=None):
    mode = subset["caption_format"]
    try:
        text = content.decode("utf-8-sig") if file else subset["fixed_caption"]
    except UnicodeDecodeError as exc:
        raise UserError(f"文本标签文件需要使用 UTF-8 编码 {file}") from exc
    text = text.strip()
    if not text or "\0" in text:
        raise UserError(f"文本标签为空或含非法字符 {file}")
    if mode == "auto":
        mode, text = detect(text, file)
        if mode == "layout_json":
            if subset["prefix"] or subset["suffix"] or subset.get("flip"):
                raise UserError(f"自动识别到布局 JSON，含空间信息，不支持文本标签前后缀和水平翻转 {file}")
            return mode, text
        if mode != "tags":
            rules = None
    elif mode == "variants":
        text = caption_variants.parse(text, file)
    elif mode == "layout_json":
        if text.startswith("{"):
            validate_layout(text, file)
            return mode, text
        if tags is None:
            raise UserError(f"请为标签转布局提供 data.tag_csv 或使用现成布局 JSON {file}")
        return mode, to_layout(text, tags)

    def wrap(value):
        value = adjustments.labels(value, rules)
        if mode == "tags":
            value = tags_prompt(value, tags)
        return (subset["prefix"] + value + subset["suffix"]).strip()

    if mode == "variants":
        return mode, list(dict.fromkeys(map(wrap, text)))
    return mode, wrap(text)
