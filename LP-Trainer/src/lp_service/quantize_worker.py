"""Private CPU-only quantization process. No model acquisition or training."""

import json
import os
import sys
from pathlib import Path

from lp_trainer.files import UserError, plain_path
from lp_trainer.runtime import offline


def send(phase, **fields):
    print("[LP_PACK] " + json.dumps(dict(phase=phase, **fields), allow_nan=False), flush=True)


def main(home, scratch):
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    offline()
    from lp_trainer.components.registry import REGISTRY
    from .model_locations import destination
    from .model_packing import source
    from .resources import Roots

    request = json.loads(sys.stdin.buffer.read())
    roots = Roots(home, existing=True)
    target = destination(roots, request["folder"])
    if (plain_path(scratch).parent != target or not scratch.name.startswith(".lp-quant-")
            or not scratch.is_dir() or any(scratch.iterdir())):
        raise UserError("模型量化临时目录无效")
    plan = source(roots, request["params"], request["mode"], request.get("component", "transformer"))
    if plan.signature != request["signature"]:
        raise UserError("底模文件已变化，请重新预览")
    from lp_trainer.models.packing_writer import write

    result = write(REGISTRY.models[plan.base], plan, scratch / plan.component, send)
    send("result", **result)


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
    except Exception as exc:
        send("failed", error=str(exc)[:500] or type(exc).__name__)
        raise SystemExit(1) from None
