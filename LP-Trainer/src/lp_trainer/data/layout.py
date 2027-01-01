"""Build text-only MOSS layouts from a local Danbooru-style tag dictionary."""

import csv
import json
import re
from pathlib import Path

from ..files import UserError


def normalize(tag):
    return tag.replace("_", " ").strip().casefold()


def load_tags(path: Path) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not {"name", "category"} <= set(rows.fieldnames or ()):
            raise UserError("data.tag_csv 需要 name 和 category 两列")
        tags = {normalize(r["name"]): r["category"] for r in rows if r.get("name")}
    if not tags:
        raise UserError("标签分类表为空")
    return tags


def _segments(caption):
    """Protect punctuation in quoted OCR lines before splitting clauses."""
    if "\x00" in caption:
        raise UserError("文本标签含非法字符")
    quoted = []

    def stash(m):
        quoted.append(m.group())
        return f"\x00{len(quoted) - 1}"

    raw = re.sub(r'"(?:[^"\\]|\\.)*"|「[^」]*」|『[^』]*』', stash, caption)
    clauses = re.split(r"\.\s*(?=(?:on|in) the |Japanese (?:SFX|text) reads as )",
                       raw.rstrip(". \r\n"), flags=re.I)
    return clauses, quoted


def _restore(text, quoted):
    # Restore before serializing. A literal backslash-u sequence in a caption
    # must never be interpreted as an internal marker in escaped JSON.
    return re.sub(r"\x00([0-9]+)", lambda match: quoted[int(match[1])], text)


def _ocr_lines(body, quoted):
    for fragment in body.split(","):
        line = _restore(fragment.strip(), quoted)
        if len(line) >= 2 and line[0] == line[-1] == '"':
            line = line[1:-1]
        if line:
            yield line.replace("\\n", "\n")


def _tag_head(clause):
    tags = [s.strip() for s in clause.replace("\n", ",").split(",") if s.strip()]
    if not tags:
        raise UserError("标签为空")
    return list(dict.fromkeys(tags))


def tag_names(caption):
    """Only count the tag head, excluding OCR and prose clauses."""
    clauses, quoted = _segments(caption)
    return [_restore(item, quoted) for item in _tag_head(clauses[0])]


def tags_prompt(caption, categories):
    """Order the flat tag head when a dictionary is supplied. Preserve OCR and prose."""
    if caption.startswith("{"):
        try:
            if isinstance(json.loads(caption).get("summary"), dict):
                return caption
        except ValueError:
            pass
    clauses, quoted = _segments(caption)
    tags = _tag_head(clauses[0])
    if categories is not None:
        def order(tag):
            key = normalize(tag)
            if key == "masterpiece" or key.endswith(" quality"):
                return 0
            if key.startswith("score "):
                return 1
            if re.fullmatch(r"(?:year )?\d{4}", key):
                return 3
            if tag.startswith("@"):
                return 6
            return {"5": 2, "4": 4, "3": 5, "1": 6}.get(categories.get(key), 7)

        tags.sort(key=order)
    text = ". ".join([", ".join(tags), *clauses[1:]])
    return _restore(text, quoted)


def to_layout(caption: str, categories: dict) -> str:
    clauses, quotes = _segments(caption)
    meta, chars, series, artists, counts, tags, items = [], [], [], [], [], [], []
    ratings = {"safe": "sfw", "sensitive": "sfw", "sfw": "sfw",
               "nsfw": "nsfw", "explicit": "nsfw"}
    for tag in (_restore(t.strip(), quotes) for t in clauses[0].split(",")):
        if not tag:
            continue
        key = normalize(tag)
        cat = categories.get(key)
        if key in ratings:
            meta.append(ratings[key])
        elif tag.startswith("@") or cat == "1":
            if tag != "@no-artist":
                artists.append("@" + tag.lstrip("@"))
        elif cat == "4":
            chars.append(tag)
        elif cat == "3":
            series.append(tag)
        elif re.fullmatch(r"(?:\d+\+?|multiple )(?:girls?|boys?|others?)|no humans", key):
            counts.append(tag)
        elif cat == "5" or re.fullmatch(r"(?:year )?\d{4}|masterpiece|(?:best|high|low) quality", key):
            meta.append(tag)
        else:
            tags.append(tag)
    summary = {k: v for k, v in (("meta", list(dict.fromkeys(meta))), ("characters", chars),
                                 ("series", series), ("artists", artists)) if v}
    summary["caption"] = ", ".join(counts + tags)
    lettering = []
    for clause in clauses[1:]:
        ocr = re.match(r"Japanese (SFX|text) reads as (.+)", clause, flags=re.I)
        if ocr:
            label = "Japanese text" if ocr[1].casefold() == "text" else "Japanese sound effect"
            for line in _ocr_lines(ocr[2], quotes):
                lettering.append({"label": "text", "caption": label, "text": line})
            continue
        location, _, rest = clause.partition(",")
        item = {"label": "character", "position": re.sub("^(on|in) the ", "", _restore(location, quotes), flags=re.I)}
        desc = [_restore(s.strip(), quotes) for s in rest.split(",") if s.strip()]
        people = [s for s in desc if categories.get(normalize(s)) == "4"]
        if people:
            item["characters"] = people
        if details := [s for s in desc if s not in people]:
            item["caption"] = ", ".join(details)
        items.append(item)
    items.extend(lettering)
    result = {"summary": summary}
    if items:
        result["items"] = items
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
