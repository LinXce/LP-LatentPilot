"""Measure single-user MOSS prompts without importing torch or evaluating Jinja in a check."""

import hashlib
import math
import re
from pathlib import Path

from ..data.tokens import valid_token_count
from ..files import UserError, read_json

# The two single-user / thinking-enabled formats tested against the local pipeline
# and its ComfyUI Qwen3.5 split. Unrecognized templates are never guessed.
_QWEN_FORMATS = {
    "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
}
_CONTENT = re.compile(r"""{{\s*messages\[0\](?:\.content|\[['"]content['"]\])\s*}}""")
_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
          r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class Unsupported(UserError):
    """Ordinary training still supports templates not understood by dry checks."""


def _render(template):
    if hashlib.sha256(template.encode()).hexdigest() in _QWEN_FORMATS:
        return lambda prompt: ("<|im_start|>user\n" + prompt.strip()
                               + "<|im_end|>\n<|im_start|>assistant\n<think>\n")
    # Static literal prefix/suffix and the passthrough used in tiny fixtures.
    segments = _CONTENT.split(template.removesuffix("\n"))
    if len(segments) == 2 and not any("{" in x or "}" in x for x in segments):
        return lambda prompt: segments[0] + prompt + segments[1]
    raise Unsupported("当前聊天模板不支持只读 Token 统计。请使用 MOSS 原版分词器或关闭 Token 分桶和单批预算，并将文本编码批次设为 1")


def _load(files, config):
    from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers

    if "tokenizer.json" in files:
        tok = Tokenizer.from_file(str(files["tokenizer.json"]))
    else:
        # Reconstruct only the data used by Qwen2Tokenizer for a split vocabulary.
        tok = Tokenizer(models.BPE.from_file(str(files["vocab.json"]), str(files["merges.txt"])))
        for _, token in sorted(config["added_tokens_decoder"].items(), key=lambda kv: int(kv[0])):
            tok.add_tokens([AddedToken(**{k: token[k] for k in (
                "content", "single_word", "lstrip", "rstrip", "normalized", "special") if k in token})])
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    tok.no_padding()
    tok.no_truncation()
    return tok


def counter(part):
    files = {Path(f["path"]).name: Path(f["path"]) for f in part["files"]}
    try:
        cfg = read_json(files["tokenizer_config.json"])
        fmt = files.get("chat_template.jinja")
        template = fmt.read_text(encoding="utf-8-sig") if fmt else cfg.get("chat_template", "")
        render = _render(template)
        tok = _load(files, cfg)
    except UserError:
        raise
    except Exception as exc:
        raise Unsupported(f"model.tokenizer 无法用于 Token 统计，{exc}") from exc
    return lambda text: len(tok.encode(render(text)).ids)


def measure(part, cfg, samples, *, bind=False, check=None, stride=16, encode=None, conditions=None):
    """Count each distinct prompt once. Bind lengths only for token-aware runs."""
    if encode is None:
        encode = counter(part)
    limit = cfg["data"]["max_tokens"]
    lengths, observed = {}, []

    def length(prompt, label):
        if prompt not in lengths:
            if check and len(lengths) % 64 == 0:
                check()
            size = encode(prompt)
            if not valid_token_count(size, limit):
                if not size:
                    raise UserError(f"{label} 分词结果为空，请检查文本标签与聊天模板")
                raise UserError(f"{label} 含模板共 {size} 个 token，超出 data.max_tokens={limit}。"
                                "可以调大该值或设为 0 取消限制")
            lengths[prompt] = size
        return lengths[prompt]

    empty = length("", "空提示") if cfg["data"]["caption_dropout"] else 0
    maximum = 0
    for row in samples:
        size = length(row["prompt"], row["caption"] or row["image"])
        bound = size
        for option in row.get("caption_variants", ()):
            count = length(option["prompt"], row["caption"] or row["image"])
            if bind:
                option["text_tokens"] = count
            bound = max(bound, count)
        if not row["flip"] and not row.get("scale_variant"):
            observed.append(bound)
        longest = bound if row.get("validation") else max(empty, bound)
        maximum = max(maximum, longest)
        if bind:
            w, h = row["bucket"]
            row.update(text_tokens=size, budget_text=longest, image_tokens=w // stride * (h // stride))
    if not observed:
        raise UserError("没有可统计的文本标签")
    for condition in (conditions or {}).values():
        length(condition["prompt"], condition["image"])
    observed.sort()
    n = len(observed)
    histogram = {}
    for size in observed:
        ceiling = max(64, 1 << (size-1).bit_length())
        histogram[ceiling] = histogram.get(ceiling, 0) + 1
    return dict(minimum=observed[0], maximum=observed[-1], median=observed[(n-1)//2],
                p95=observed[math.ceil(n*.95)-1], average=round(sum(observed)/n, 1),
                count=n, empty=empty, longest=maximum, limit=limit,
                bins=[{"from": 1 if k == 64 else k//2+1, "to": k, "files": v}
                      for k,v in histogram.items()])
