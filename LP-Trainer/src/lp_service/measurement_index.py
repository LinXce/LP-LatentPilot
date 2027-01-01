"""Small bounded local indexes. No prompts, paths, workflow documents or weights."""
import logging
import math
import time

from lp_trainer import __version__
from lp_trainer.files import plain_path, read_json, write_json
from lp_trainer.identity import measured_inputs

TTL = 30 * 86400
LIMIT = 32
REPEATS = 5
_DEVICE = ("name", "driver", "torch", "engine", "capability", "total_mib")


def reports(home, name):
    path = plain_path(home / name)
    if path.is_file() and path.stat().st_size <= 512 * 1024:
        data = read_json(path)
        if isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("reports"), list):
            now = time.time()
            for report in data["reports"][:LIMIT]:
                if (isinstance(report, dict) and type(report.get("measured_at")) is int
                        and now - TTL < report["measured_at"] <= now):
                    yield report


def append(home, name, record):
    # One service owns the home and only one speed probe can run at a time.
    try:
        old = list(reports(home, name))
    except (OSError, ValueError, RecursionError):
        old = []
    try:
        write_json(plain_path(home / name), dict(version=1, reports=[record, *old[:LIMIT - 1]]))
    except (OSError, ValueError, RecursionError):
        logging.warning("本机测速索引不可写，已保留本次测速结果", exc_info=True)


def positive(value):
    return type(value) in (int, float) and 0 < value < 1e9 and math.isfinite(value)


def device(machine):
    return {k: machine.get(k) for k in _DEVICE}


def same_card(saved, card):
    return (isinstance(saved, dict) and saved.get("engine") == __version__ and card.get("driver")
            and all(card.get(k) == saved.get(k) for k in ("driver", "name", "capability", "torch"))
            and positive(saved.get("total_mib")) and positive(card.get("total_mib"))
            and abs(saved["total_mib"] - card["total_mib"]) <= 256)


def signature(identity):
    return measured_inputs(*(identity.get(k) for k in ("data", "hashes", "adapter_sources", "resume")))
