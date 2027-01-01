"""Local version inspection. Safe to call before starting a worker, even from setup."""

import json
import re
import sys

from lp_trainer import __version__
from lp_trainer.doctor import diagnose
from lp_trainer.pins import installed, summary

from .paths import suite_root


def _message(text):
    if not isinstance(text, str) or len(text) > 240 or re.search(r'[/\\:\x00-\x1f@]', text):
        return "依赖信息异常，请在本机检查环境"
    return text


def report(*, cuda=False):
    """Only the allowlisted metadata leaves the service. No GPU initialization or full verification."""
    health = diagnose(cuda=cuda)
    root = suite_root()
    lock = summary(root / "LP-Trainer") if root else None
    recorded = health["installed_version"]
    if recorded and not re.fullmatch(r"[a-zA-Z0-9.+_-]{1,63}", recorded):
        recorded = None
    return {
        "ok": health["ok"],
        "engine_version": __version__,
        "installed_version": recorded,
        "platform": sys.platform,
        "python": health["python"],
        "dependencies": {name: installed(name) for name in health["dependencies"]},
        "service": {name: installed(name) for name in ("fastapi", "uvicorn", "tomli-w")},
        "errors": [_message(m) for m in health["errors"]],
        "warnings": [_message(m) for m in health["warnings"]],
        "lock": lock,
        **({"cuda": health["gpu"]} if cuda else {}),
    }


def verify():
    """Explicit installation smoke test in a disposable process. No network or GPU work."""
    from lp_trainer.runtime import offline

    offline()
    import importlib

    for name in ("torch", "numpy", "safetensors.torch", "PIL.Image", "transformers",
                 "diffusers", "fastapi", "uvicorn", "tomli_w", "lp_service.api"):
        importlib.import_module(name)
    result = report()
    if not result["ok"] or not result["lock"] or result["lock"]["differences"] or result["lock"]["lock_changed"]:
        raise ValueError("独立运行环境未通过依赖检查")
    return result


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--verify"], ["--cuda"]):
        raise SystemExit(2)
    output = verify() if "--verify" in sys.argv else report(cuda="--cuda" in sys.argv)
    print(json.dumps(output, ensure_ascii=False))
