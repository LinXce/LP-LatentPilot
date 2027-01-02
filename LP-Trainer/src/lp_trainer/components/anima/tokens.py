"""Anima uses both raw Qwen3 IDs and T5 IDs, without chat formatting."""

from pathlib import Path

from ...data.tokens import valid_token_count
from ...files import UserError, read_json
from ...models.token_plan import _load, measure

# Anima's training convention includes zero context up to this length in SDPA.
# Only the real vectors are cached; keys/values are padded inside the DiT.
CONTEXT_FLOOR = 512


def _files(paths):
    files = {p.name: p for p in paths}
    if len(files) != len(paths) or files.keys() != {
        "tokenizer_config.json", "merges.txt", "vocab.json", "tokenizer.json",
    }:
        raise UserError("Anima 的分词器目录需要 Qwen3 词表、合并规则及配置，还有 T5 的 tokenizer.json")
    return files


def validate(paths):
    files = _files(paths)
    # Never guess a tokenizer family from a filename, including when both
    # directories happen to contain a tokenizer.json.
    cfg = read_json(files["tokenizer_config.json"])
    t5 = read_json(files["tokenizer.json"])
    added = cfg.get("added_tokens_decoder") if isinstance(cfg, dict) else None
    eos = added.get("151643") if isinstance(added, dict) else None
    if not isinstance(eos, dict) or eos.get("content") != "<|endoftext|>":
        raise UserError("Anima 需要 Qwen3 词表与 tokenizer_config.json")
    if (not isinstance(t5, dict) or not isinstance(t5.get("model"), dict)
            or not isinstance(t5["model"].get("vocab"), list)
            or not 32000 <= len(t5["model"]["vocab"]) <= 32128):
        raise UserError("Anima 需要独立的 T5 词表，请检查 t5/tokenizer.json")


class DualTokenizer:
    def __init__(self, part, limit=0):
        from tokenizers import Tokenizer

        files = _files([Path(f["path"]) for f in part["files"]])
        self.limit = limit
        try:
            self.t5 = Tokenizer.from_file(str(files.pop("tokenizer.json")))
            self.t5.no_truncation()
            self.t5.no_padding()
            self.qwen = _load(files, read_json(files["tokenizer_config.json"]))
        except Exception as exc:
            raise UserError(f"Anima 无法加载双分词器，{exc}") from exc
        if (self.t5.encode("").ids != [1] or self.t5.encode("cat").ids != [1712, 1]
                or self.qwen.encode("cat").ids != [4616]
                or self.qwen.token_to_id("<|endoftext|>") != 151643
                or self.t5.get_vocab_size() > 32128 or self.qwen.get_vocab_size() > 151936):
            raise UserError("分词器与 Anima 的 Qwen3 和 T5 词表不匹配")

    def __call__(self, text):
        source = self.qwen.encode(text, add_special_tokens=False).ids
        target = self.t5.encode(text).ids
        for label, ids, size in (("Qwen3", source, 151936), ("T5", target, 32128)):
            if ids and (min(ids) < 0 or max(ids) >= size):
                raise UserError(f"Anima 的 {label} Token 编号越界")
            if not valid_token_count(max(1, len(ids)), self.limit):
                raise UserError(f"Anima 的 {label} 编码含 {len(ids)} 个 Token，超出 data.max_tokens={self.limit}")
        if not target:
            raise UserError("Anima 的 T5 缺少结束标记")
        return source, target


def lengths(part, cfg, samples, *, bind=False, check=None, stride=16, conditions=None):
    tokenizer = DualTokenizer(part, cfg["data"]["max_tokens"])
    shapes = {}

    def count(prompt):
        if prompt not in shapes:
            source, target = tokenizer(prompt)
            shapes[prompt] = len(source), len(target)
        return shapes[prompt][1]

    result = measure(part, cfg, samples, bind=bind, check=check, stride=stride, encode=count)
    # Preview lengths must not change training statistics or dynamic batches.
    result["source_maximum"] = max(s for s, _ in shapes.values())
    result["context_floor"] = CONTEXT_FLOOR
    if bind:
        for row in samples:
            row["source_tokens"] = shapes[row["prompt"]][0]
            for alt in row.get("caption_variants", ()):
                alt["source_tokens"] = shapes[alt["prompt"]][0]
            row["budget_text"] = max(CONTEXT_FLOOR, row["budget_text"])
        for row in (conditions or {}).values():
            prompt = row["prompt"]
            row["text_tokens"] = count(prompt)
            row["source_tokens"] = shapes[prompt][0]
    return result
