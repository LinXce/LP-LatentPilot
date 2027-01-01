"""Validate local tokenizer data without importing torch or executing template code."""

import json
import re
from pathlib import Path

from ..files import UserError, read_json


def validate(paths, *, vocab_size=None, partial=False):
    files = {p.name: p for p in paths if p.is_file()}
    config = files.get("tokenizer_config.json")
    template = files.get("chat_template.jinja")
    settings = read_json(config) if config else {}
    text = template.read_text(encoding="utf-8-sig") if template else settings.get("chat_template")
    if (not partial or template) and (not isinstance(text, str) or not text.strip()):
        raise UserError("tokenizer 缺少有效的聊天模板")
    try:
        if path := files.get("tokenizer.json"):
            raw = read_json(path)
            model = raw.get("model")
            if not isinstance(model, dict):
                raise UserError(f"tokenizer.json 缺少有效的 model {path}")
            vocab = model.get("vocab")
            added = raw.get("added_tokens", [])
            if not isinstance(added, list) or not all(isinstance(t, dict) for t in added):
                raise UserError(f"tokenizer.json 的 added_tokens 无效 {path}")
            extras = [item.get("id") for item in added]
        elif path := files.get("vocab.json"):
            vocab, extras = read_json(path), []
            if "merges.txt" not in files or not files["merges.txt"].stat().st_size:
                raise UserError(f"分件 tokenizer 缺少 merges.txt {path.parent}")
        elif partial:
            return
        else:
            raise UserError("tokenizer 缺少词表")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UserError(f"tokenizer 文件格式无效 {path}") from exc
    if not isinstance(vocab, dict) or not vocab:
        raise UserError(f"tokenizer 词表无效 {path}")
    for tokens in (vocab.values(), extras):
        if any(type(i) is not int or i < 0 or (vocab_size is not None and i >= vocab_size) for i in tokens):
            raise UserError(f"tokenizer 词表 ID 与文本编码器词表大小不匹配 {path}")


def validate_empty_condition(part):
    """Read metadata only. Never execute a local Jinja template in a dry check."""
    files = {Path(item["path"]).name: Path(item["path"]) for item in part["files"]}
    path, config = files.get("tokenizer.json"), files.get("tokenizer_config.json")
    if not path or not config:
        return
    text = files.get("chat_template.jinja")
    settings = read_json(config)
    template = text.read_text(encoding="utf-8-sig") if text else settings.get("chat_template", "")
    # Only an exact passthrough is decidable without evaluating arbitrary templates.
    if not re.fullmatch(r"""{{\s*messages\[0\](?:\.content|\[['"]content['"]\])\s*}}\n?""", template):
        return
    if settings.get("add_bos_token") or settings.get("add_eos_token"):
        return
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return  # Minimal CLI installations can still inspect a configuration.
    try:
        ids = Tokenizer.from_file(str(path)).encode("").ids
    except Exception as exc:
        raise UserError("tokenizer.json 无法编码空提示词") from exc
    if not ids:
        raise UserError("sample.negative_prompt 经过当前聊天模板后为空，请填写负向提示词或将引导系数设为 1")
