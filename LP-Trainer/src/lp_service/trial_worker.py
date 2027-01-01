"""Short-lived local comparison worker. Accept prepared inputs only from the parent."""

import json
import sys
from pathlib import Path

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError, exclusive_lock, lock_held, plain_path, read_json
from lp_trainer.identity import snapshot_defaults
from lp_trainer.models.inventory import LiveVerification
from lp_trainer.models.scope import limited_to
from lp_trainer.runtime import offline

from .inspection import actual_hashes, authorized
from .processes import locks
from .resources import Roots


def send(phase, **values):
    print("[LP_TRIAL] " + json.dumps({"phase": phase, **values}, allow_nan=False), flush=True)


def verification(kind, **data):
    if kind in ("model_reading", "model_verified"):
        send("verifying", model_bytes=data["bytes"], model_total=data["total"])


def main(home, scratch):
    offline()
    from lp_trainer.weight_trials import render

    request = json.loads(sys.stdin.buffer.read())
    roots = Roots(home, existing=True)
    origin = "local" if request.get("local") else request["run"]
    if scratch.parent != plain_path(roots.home / "trials" / origin) or scratch.name != request["id"]:
        raise UserError("对比目录无效")
    cfg = snapshot_defaults(request["config"])
    primary, secondary = locks(cfg["runtime"]["device"])
    with exclusive_lock(primary), limited_to(authorized(roots)):
        if lock_held(secondary):
            raise UserError("设备仍有训练进程，请在空闲后重试")
        send("verifying")
        model = REGISTRY.resolve(cfg).model
        progress = LiveVerification(verification)
        if request.get("local"):
            from .local_sampling import resolve

            parts = resolve(roots, request, cfg, model, emit=progress)
        else:
            parts = recorded_model(request, cfg, model, emit=progress)
        render(cfg, parts, scratch, request, send)
    send("result")


def recorded_model(request, cfg, model, *, emit=None):
    saved = read_json(plain_path(Path(request["source"]) / "resolved.json"))
    if saved.get("run_id") != request["run"]:
        raise UserError("任务目录与权重不匹配")
    parts = model.resolve(cfg["model"], full=True, acquire=False, emit=emit)
    actual = actual_hashes(parts)
    if not actual or any(actual.get(k) != v for k, v in request["hashes"].items()):
        raise UserError("本机底模文件与训练时不一致")
    if ({name: part["digest"] for name, part in parts.items()} != saved["identity"]["components"]
            or sorted(actual.values()) != sorted(actual_hashes(saved["components"]).values())):
        raise UserError("本机模型分件与运行记录不一致")
    return parts


if __name__ == "__main__":
    try:
        main(plain_path(Path(sys.argv[1])), plain_path(Path(sys.argv[2])))
    except Exception as exc:
        send("failed", error=str(exc)[:500] or type(exc).__name__)
        sys.exit(1)
