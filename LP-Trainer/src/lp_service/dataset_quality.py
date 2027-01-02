"""Bounded, opt-in analysis of an existing gallery. No threads outlive a page request."""

import time
from collections import Counter
from functools import lru_cache

from lp_trainer.data.captions import detect, validate_layout
from lp_trainer.data.layout import normalize, tag_names
from lp_trainer.files import file_stamp, sha256

from .dataset_media import caption_text, opened

ISSUES = ("unreadable", "bad_caption", "duplicate", "small", "wide")
FILTERS = ("review", *ISSUES)
_BITS = {key: 1 << i for i, key in enumerate(ISSUES)}
_BATCH = 24


@lru_cache(maxsize=1 << len(ISSUES))
def _issue_names(bits):
    """Only the bit mask is shared. No per-image names, paths or session data."""
    return ("review", *(key for key, flag in _BITS.items() if bits & flag))


class Quality:
    def __init__(self, mode):
        self.mode = mode
        self.flags = bytearray()
        self.first = {}
        self.groups = {}
        self.words = Counter()
        self.limited = False
        self.sizes = [0, 0, 0]
        self.done = False

    def _caption(self, roots, index, i):
        entry = index.entries[i]
        if entry.state != "paired":
            return
        try:
            text = caption_text(index.file(roots, i, caption=True))["text"]
            if self.mode == "variants":
                from lp_trainer.data.caption_variants import parse

                parse(text, entry.caption)
            if self.mode == "layout_json" and text.startswith("{"):
                validate_layout(text, entry.caption)
            mode = detect(text.strip(), entry.caption)[0] if self.mode == "auto" else self.mode
            if mode != "tags" or text.startswith("{"):
                return
            if len(text) > 16_384:
                self.limited = True
                return
            tags = tag_names(text)
        except (ValueError, OSError):
            self.flags[i] |= _BITS["bad_caption"]
            return
        # Count images containing a tag once, not repeated occurrences in a caption.
        seen = set()
        for raw in tags:
            tag = normalize(raw)
            if not tag or tag in seen:
                continue
            if len(tag) > 80 or (len(self.words) >= 8192 and tag not in self.words):
                self.limited = True
                continue
            seen.add(tag)
            self.words[tag] += 1

    def _photo(self, roots, index, i):
        try:
            path = index.file(roots, i)
            before = file_stamp(path.stat())
            with opened(path) as (source, width, height):
                source.load()  # Include truncated/undecodable bodies, not just headers.
            digest = bytes.fromhex(sha256(path))
            if file_stamp(path.stat()) != before:
                raise ValueError("图片已变化")
        except (ValueError, OSError, EOFError, IndexError, TypeError):
            self.flags[i] |= _BITS["unreadable"]
            return
        side = min(width, height)
        self.sizes[0 if side < 512 else 1 if side < 1024 else 2] += 1
        if side < 512:
            self.flags[i] |= _BITS["small"]
        if max(width, height) > side * 3:
            self.flags[i] |= _BITS["wide"]
        first = self.first.setdefault(digest, i)
        if first != i:
            # A group is shared by all members, even for thousands of identical files.
            group = self.groups.setdefault(first, [first])
            group.append(i)
            self.groups[i] = group
            self.flags[i] |= _BITS["duplicate"]
            self.flags[first] |= _BITS["duplicate"]

    def advance(self, roots, index):
        total = len(index.entries)
        deadline = time.monotonic() + 0.45
        for i in range(len(self.flags), min(total, len(self.flags) + _BATCH)):
            self.flags.append(0)
            try:
                self._photo(roots, index, i)
                self._caption(roots, index, i)
            except Exception:
                # Discard an incomplete pass. Never label an unvisited photo clean.
                self.__init__(self.mode)
                raise
            if time.monotonic() >= deadline:
                break
        if len(self.flags) == total:
            self.first.clear()
            self.done = True
        return {"scanned": len(self.flags), "total": total, "done": self.done}

    def summary(self):
        return {"sizes": self.sizes, "tags": self.words.most_common(6), "limited": self.limited}

    def issues(self, i, state):
        bits = self.flags[i]
        if not bits:
            return ("review",) if state in ("missing", "conflict") else ()
        return _issue_names(bits)

    def peer(self, i, entries):
        group = self.groups.get(i)
        if group:
            other = group[1] if i == group[0] else group[0]
            return {"count": len(group), "name": entries[other].name}
