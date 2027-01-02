"""Multiple alternative captions for one image, independent of repeats and crops."""
import json

from ..files import UserError

LENGTHS = ("long", "medium", "short")


def parse(text, file):
    def object_from(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate caption")
        return result

    try:
        doc = json.loads(text, object_pairs_hook=object_from)
    except (ValueError, RecursionError) as exc:
        raise UserError(f"多长度 JSON 解析失败 {file}") from exc
    return values(doc, file)


def values(doc, file):
    try:
        if not isinstance(doc, dict) or doc.keys() - set(LENGTHS):
            raise ValueError("expected long, medium, short")
        values = []
        for key in LENGTHS:
            if key not in doc:
                continue
            value = doc[key]
            if not isinstance(value, str) or "\0" in value:
                raise ValueError("caption must be a string")
            value.encode("utf8")
            if value.strip():
                values.append(value.strip())
        if not values:
            raise ValueError("empty")
        return list(dict.fromkeys(values))
    except (ValueError, RecursionError) as exc:
        raise UserError(f"多长度 JSON 只接受 long、medium、short 字符串，至少填写一条有效文本 {file}") from exc


def texts(samples):
    """Flatten text entries only. Each image still owns exactly one training row."""
    for sample in samples:
        yield sample
        yield from sample.get("caption_variants", ())
