"""Bind a desktop reopen operation to one local Canvas service, never just a port."""

import os
import re
import secrets
import sys
from contextlib import contextmanager
from pathlib import Path

from lp_trainer.files import UserError, plain_path, read_json, write_json

FILENAME = "canvas-instance.json"


def descriptor(home):
    path = plain_path(home / FILENAME)
    try:
        if path.stat().st_size <= 1024 * 1024:
            record = read_json(path)
            if record.get("kind") == "lp-canvas-v1" and re.fullmatch(
                "[0-9a-f]{48}", str(record.get("instance"))
            ):
                return record
    except FileNotFoundError:
        return None
    except ValueError:
        pass
    raise UserError(f"无法识别本机服务记录，已保留原文件。请检查 {path}")


@contextmanager
def advertise(app, home: Path, port: int, canvas: Path | None):
    """The caller owns service.lock. A stale file alone never represents a live service."""
    if not canvas:
        yield
        return
    path = plain_path(home / FILENAME)
    previous = descriptor(home)
    record = {
        "kind": "lp-canvas-v1",
        "instance": secrets.token_hex(24),
        "port": port,
        "canvas": os.path.abspath(canvas),
        "python": os.path.abspath(sys.executable),
        "picker": app.state.roots.allow_picker,
    }
    app.state.instance = record["instance"]
    app.state.roots.desktop_instance = record["instance"]
    write_json(path, record, replace=previous is not None)
    try:
        yield
    finally:
        app.state.roots.desktop_instance = ""
        # Never remove another file if a user replaced the descriptor.
        try:
            if descriptor(home) == record:
                path.unlink(missing_ok=True)
        except (OSError, UserError):
            pass
