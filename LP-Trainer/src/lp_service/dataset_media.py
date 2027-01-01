"""Bounded per-item decoding. Never expose an original file or its metadata."""

import base64
from contextlib import contextmanager
from io import BytesIO
from struct import error as StructError

from fastapi.responses import Response
from PIL import Image, ImageOps

from .errors import Problem, require


def caption_text(path):
    with path.open("rb") as fp:
        raw = fp.read(1024 * 1024 + 1)
    require(len(raw) <= 1024 * 1024, "文本标签超过 1 MiB")
    try:
        content = raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        raise Problem("文本标签需要使用 UTF-8 编码") from None
    require(content and "\0" not in content, "文本标签为空或含非法字符")
    return {"name": path.name, "text": content}


@contextmanager
def opened(path):
    """Keep the same image limits for thumbnails and opt-in quality checks."""
    try:
        with path.open("rb") as fp:
            require(path.stat().st_size <= 96 * 1024 * 1024, "文件超过 96 MiB，无法预览")
            with Image.open(fp, formats=("JPEG", "PNG", "WEBP", "BMP")) as source:
                width, height = source.size
                require(width * height <= 48_000_000, "图片超过 4800 万像素，无法预览")
                require(not getattr(source, "is_animated", False), "不支持预览动图")
                orientation = source.getexif().get(274, 1)
                if orientation in (5, 6, 7, 8):
                    width, height = height, width
                yield source, width, height
    except Problem:
        raise
    except (OSError, ValueError, SyntaxError, OverflowError, EOFError, IndexError, StructError,
            Image.DecompressionBombError):
        raise Problem("图片损坏或格式不支持", code="image") from None


def render(path, *, large):
    side = 2048 if large else 320
    output = BytesIO()
    with opened(path) as (source, width, height):
        # JPEG can reduce at decode. Resize before rotating to avoid a
        # second full-resolution copy of large camera images.
        source.thumbnail((side, side), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(source)
        alpha = "A" in image.getbands() or "transparency" in image.info
        image = image.convert("RGBA" if alpha else "RGB")
        image.info.clear()
        kind = "PNG" if alpha else "JPEG"
        image.save(output, kind, quality=91 if large else 82)
    mime = "image/" + kind.lower()
    if large:
        return Response(output.getvalue(), media_type=mime)
    data = base64.b64encode(output.getvalue()).decode("ascii")
    return {"url": f"data:{mime};base64,{data}", "width": width, "height": height}
