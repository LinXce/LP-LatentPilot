"""Session-scoped, read-only browsing of a bound dataset, independent of preflight."""

import os
import secrets
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import Query

from lp_trainer import config
from lp_trainer.data.captions import detect, extensions, preferred
from lp_trainer.data.samples import IMAGES
from lp_trainer.files import UserError, plain_path

from .dataset_media import caption_text, render
from .dataset_pages import GalleryPages
from .dataset_pairs import PairIndex
from .dataset_quality import Quality
from .errors import Problem, require
from .library_content import DATA_PATH, resolve_path

_PAGE = 48


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    state: str
    caption: str | None


@dataclass(frozen=True, slots=True)
class Index:
    ref: str
    entries: tuple[Entry, ...]
    skipped: int
    quality: Quality
    _pages: GalleryPages = field(default_factory=GalleryPages, init=False, compare=False, repr=False)

    def page(self, key, offset=0, q="", state="all"):
        selected = self._pages.select(self.entries, self.quality, q, state)
        items = []
        for i in selected.indices[offset:offset + _PAGE]:
            entry = self.entries[i]
            item = {"id": i, "name": entry.name, "state": entry.state}
            if selected.checked:
                item.update(issues=self.quality.issues(i, entry.state)[1:], peer=self.quality.peer(i, self.entries))
            items.append(item)
        return {"key": key, "offset": offset, "limit": _PAGE, "total": len(selected.indices),
                "counts": selected.counts.copy(), "items": items, "skipped": self.skipped,
                **({"quality": self.quality.summary()} if selected.checked else {})}

    def file(self, roots, item, *, caption=False):
        require(0 <= item < len(self.entries), "未找到图片，请刷新", status=404)
        entry = self.entries[item]
        name = entry.caption if caption else entry.name
        require(name, "没有唯一匹配的文本标签", status=404)
        # Recheck the current binding and every component, including directories
        # that may have been replaced by junctions after the listing was built.
        folder = resolve_path(roots, DATA_PATH, self.ref)
        path = plain_path(folder / name)
        require(path.is_file() and path.resolve().is_relative_to(folder.resolve()),
                "文件已移动或删除，请刷新图片列表", status=404)
        return path


def scan(roots, payload, *, first_only=False):
    require(isinstance(payload, dict), "请提供数据集设置")
    ref = payload.get(DATA_PATH)
    folder = resolve_path(roots, DATA_PATH, ref)

    def setting(key):
        field = config.COMMON_FIELDS[key]
        return config.parse_value(key, field, payload.get(key, field.default))

    recursive = setting("data.recursive")
    mode = "fixed" if first_only else setting("data.caption_format")
    suffixes = extensions(mode, setting("data.caption_extension"))
    # Same relative, case-insensitive stem as training. Keep conflicts visible
    # instead of aborting the entire gallery at the first unpaired image.
    images, captions = {}, {}
    pending = [folder]
    first = None
    skipped = seen = 0
    while pending:
        directory = pending.pop()
        # Match the gallery's (casefolded relative stem, original filename) order.
        # Once a first image is known, later directory prefixes cannot improve it.
        if first and directory.relative_to(folder).as_posix().casefold() + "/" > first[0]:
            continue
        children = []
        try:
            with os.scandir(plain_path(directory)) as files:
                for child in files:
                    seen += 1
                    require(seen <= 200_000, "目录过大，请选择较小的子目录预览")
                    try:
                        if child.is_symlink() or child.is_junction():
                            continue
                        if child.is_dir(follow_symlinks=False):
                            if recursive:
                                children.append(Path(child.path))
                            continue
                        path = Path(child.path)
                        suffix = path.suffix.lower()
                        if (suffix not in IMAGES and suffix not in suffixes) or not child.is_file(follow_symlinks=False):
                            continue
                        relative = path.relative_to(folder)
                        stem = relative.with_suffix("").as_posix().casefold()
                        if first_only:
                            candidate = (stem, relative.as_posix())
                            if first is None or candidate < first:
                                first = candidate
                            continue
                        group = images if suffix in IMAGES else captions
                        group.setdefault(stem, []).append(relative.as_posix())
                    except OSError:
                        skipped += 1
        except OSError:
            if directory == folder:
                raise Problem("无法读取数据集目录，请检查访问权限", code="disk") from None
            skipped += 1
        if first_only:
            children.sort(key=lambda path: path.name.casefold() + "/", reverse=True)
        pending.extend(children)
    if first:
        images[first[0]] = [first[1]]
    entries = []
    for stem, names in sorted(images.items()):
        matches = preferred(captions.get(stem, ()), suffixes)
        if len(names) > 1 or len(matches) > 1:
            state = "conflict"
        elif not suffixes:
            state = "fixed"
        else:
            state = "paired" if matches else "missing"
        for name in sorted(names):
            entries.append(Entry(name, state, matches[0] if state == "paired" else None))
    return Index(ref, tuple(entries), skipped, Quality(mode))


def register(app, roots):
    indexes = OrderedDict()
    matches = {}

    def prune():
        while len(indexes) > 4:
            indexes.popitem(last=False)
        for pair in list(matches):
            if not all(key in indexes for key in pair):
                del matches[pair]
    lock = threading.Lock()
    scanning = threading.Lock()
    decoding = threading.BoundedSemaphore(2)
    analyzing = threading.Lock()

    def lookup(key):
        with lock:
            require(key in indexes, "预览已过期，请刷新图片列表", code="expired", status=410)
            indexes.move_to_end(key)
            return indexes[key]

    @app.post("/api/v1/library/paired")
    def paired(body: dict):
        with scanning:
            sides = [scan(roots, {DATA_PATH: body.get(side), "data.recursive": True,
                                   "data.caption_format": "fixed"}) for side in ("negative", "positive")]
            match = PairIndex(*sides)
        keys = [secrets.token_urlsafe(18) for _ in sides]
        with lock:
            indexes.update(zip(keys, sides, strict=True))
            prune()
            matches[tuple(keys)] = match
        return match.page(*sides, keys)

    @app.get("/api/v1/library/paired/{negative}/{positive}")
    def pairs(negative: str, positive: str, offset: int = Query(default=0, ge=0),
              q: str = Query(default="", max_length=150), issues: bool = False):
        with lock:
            match = matches.get((negative, positive))
            require(match, "配对预览已过期，请刷新图片列表", code="expired", status=410)
            indexes.move_to_end(negative)
            indexes.move_to_end(positive)
            sides = indexes[negative], indexes[positive]
        return match.page(*sides, [negative, positive], offset, q, issues)

    @app.post("/api/v1/library/gallery/cover")
    def cover(body: dict):
        # Hover previews never allocate or evict a gallery session. Drop incidental
        # requests instead of building a queue behind an explicit gallery scan.
        require(scanning.acquire(False), "正在读取其他数据集", status=409)
        try:
            index = scan(roots, body.get("payload"), first_only=True)
        finally:
            scanning.release()
        if not index.entries:
            return None
        with decoding:
            path = index.file(roots, 0)
            return {"name": path.name, **render(path, large=False)}

    @app.post("/api/v1/library/gallery")
    def open_gallery(body: dict):
        with scanning:
            index = scan(roots, body.get("payload"))
        key = secrets.token_urlsafe(18)
        with lock:
            indexes[key] = index
            prune()
        return index.page(key)

    @app.get("/api/v1/library/gallery/{key}")
    def page(key: str, offset: int = Query(default=0, ge=0),
             q: str = Query(default="", max_length=150), state: str = "all"):
        return lookup(key).page(key, offset, q, state)

    @app.post("/api/v1/library/gallery/{key}/quality")
    def quality(key: str):
        # The caller requests one bounded chunk at a time. Closing the gallery
        # or pressing pause stops scheduling work without a background scanner.
        require(analyzing.acquire(False), "已有图片检查正在进行，请稍后继续", status=409)
        try:
            index = lookup(key)
            with decoding:
                return index.quality.advance(roots, index)
        finally:
            analyzing.release()

    @app.get("/api/v1/library/gallery/{key}/{item}/caption")
    def caption(key: str, item: int):
        index = lookup(key)
        result = caption_text(index.file(roots, item, caption=True))
        if index.quality.mode == "auto":
            try:
                mode, value = detect(result["text"], result["name"])
                result["mode"] = mode
                if mode == "variants":
                    result["variants"] = value
            except UserError as exc:
                result["warning"] = str(exc)
        return result

    @app.post("/api/v1/library/gallery/{key}/{item}/preview")
    def preview(key: str, item: int, body: dict):
        from .dataset_adjustments import preview

        with decoding:
            return preview(lookup(key).file(roots, item), body)

    @app.get("/api/v1/library/gallery/{key}/{item}/{size}")
    def image(key: str, item: int, size: str):
        require(size in ("thumb", "large"), "预览尺寸无效", status=404)
        with decoding:
            return render(lookup(key).file(roots, item), large=size == "large")
