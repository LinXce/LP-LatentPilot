"""Krea 2 text protocol shared by token budgeting and the Qwen3-VL worker."""

from pathlib import Path

from ...data.tokens import valid_token_count
from ...files import UserError, read_json
from ...models.token_plan import _load

# Qwen3-VL chat wire format. The 34-token system and user heading conditions
# the encoder but is cut off before K2's text fusion. The suffix remains.
PREFIX = (151644, 8948, 198, 74785, 279, 2168, 553, 44193, 279, 1894, 11, 6083, 11, 1379, 11,
          10434, 11, 12194, 11, 1467, 11, 27979, 11871, 315, 279, 6171, 323, 4004, 25, 151645,
          198, 151644, 872, 198)
SUFFIX = (151645, 198, 151644, 77091, 198)


def tokenizer(paths):
    files = {p.name: p for p in paths}
    try:
        cfg = {} if "tokenizer.json" in files else read_json(files["tokenizer_config.json"])
        tok = _load(files, cfg)
        if (not 151646 <= tok.get_vocab_size() <= 151936
                or tok.encode("<|im_start|>user\n", add_special_tokens=False).ids != list(PREFIX[-3:])
                or tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids != list(SUFFIX)
                or tok.encode("Describe the image", add_special_tokens=False).ids != list(PREFIX[3:6])):
            raise UserError("Krea 2 的 tokenizer 与 Qwen3-VL-4B 不匹配")
        return tok
    except UserError:
        raise
    except Exception as exc:
        raise UserError(f"无法加载 Krea 2 的 Qwen3-VL 分词器，{exc}") from exc


def from_part(part):
    return tokenizer([Path(file["path"]) for file in part["files"]])


def ids(tok, prompt):
    return [*PREFIX, *tok.encode(prompt, add_special_tokens=False).ids, *SUFFIX]


def checked_ids(tok, sample, limit):
    values = ids(tok, sample["prompt"])
    size = len(values) - len(PREFIX)
    if min(values) < 0 or max(values) >= 151936:
        raise UserError("Krea 2 分词结果超出 Qwen3-VL 词表范围")
    if not valid_token_count(size, limit):
        label = sample.get("caption") or sample.get("image") or "提示词"
        raise UserError(f"{label} 含模板后缀共 {size} 个 Token，超出 data.max_tokens={limit}，不会截断")
    if size != sample.get("text_tokens", size):
        raise UserError("Krea 2 编码文本长度与批次预检不一致，请核对分词器")
    return values
