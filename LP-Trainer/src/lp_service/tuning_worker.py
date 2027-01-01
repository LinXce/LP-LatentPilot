"""Private offline child. All durable training and output APIs are intentionally absent."""

import json
import sys
from pathlib import Path

from lp_trainer.files import UserError, exclusive_lock, lock_held, plain_path
from lp_trainer.models.scope import limited_to
from lp_trainer.runtime import offline

from .processes import locks
from .resources import Roots, authorized


def send(phase, **values):
    print("[LP_TUNING] " + json.dumps({"phase": phase, **values}, allow_nan=False), flush=True)


def main(home, scratch):
    offline()
    from lp_trainer.speed_probe import measure

    request = json.loads(sys.stdin.buffer.read())
    roots = Roots(home, existing=True)
    if scratch.parent != roots.home or not scratch.name.startswith("speed-"):
        raise UserError("测速目录无效")
    cfg = request["config"]
    primary, secondary = locks(cfg["runtime"]["device"])
    with exclusive_lock(primary), limited_to(authorized(roots)):
        if lock_held(secondary):
            raise UserError("设备仍有训练进程，请在空闲后重试")
        key, result = measure(cfg, scratch, send, fast=request["fast"],
                              four_bit=request["four_bit"], multi_bucket=request.get("multi_bucket", False),
                              optimize=request.get("optimize", False), known=request["known"],
                              effective_batch=request.get("effective_batch"), goal=request.get("goal", "balanced"),
                              profile=request.get("profile", False))
    send("result", signature=key, report=result)


if __name__ == "__main__":
    try:
        main(plain_path(Path(sys.argv[1])), plain_path(Path(sys.argv[2])))
    except Exception as exc:
        send("failed", error=str(exc)[:500] or type(exc).__name__)
        sys.exit(1)
