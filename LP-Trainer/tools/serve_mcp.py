"""Launch with an isolated, lightweight Python environment and this checkout's source."""

import argparse
import json
import os
import re
import subprocess
import sys
from functools import partial
from pathlib import Path

TRAINER = Path(__file__).resolve().parents[1]
PYTHON = TRAINER / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
if os.name == "nt" and (TRAINER.parent / "local/runtime/lp-runtime.json").is_file():
    PYTHON = TRAINER.parent / "local/runtime/python.exe"


def invoke(home, action, request, *, digest=None):
    """Always run the installed engine for catalog, library and runtime metadata parity."""
    from lp_service.agent.contract import REQUESTS

    if action not in REQUESTS or not isinstance(request, REQUESTS[action]):
        raise ValueError("未知工具")
    command = [
        str(PYTHON),
        "-I",
        "-B",
        "-X",
        "utf8",
        "-m",
        "lp_trainer",
        "agent",
        action,
        "--home",
        str(home),
        "--input",
        "-",
    ]
    if action == "apply":
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("请提供 plan 返回的 digest")
        command.extend(["--digest", digest])
    result = subprocess.run(
        command,
        input=request.model_dump_json(exclude_unset=True),
        capture_output=True,
        encoding="utf-8",
        timeout=1800 if action == "check" else 60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        data = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError("无法读取引擎响应，请检查 LP-Trainer 环境和版本") from exc
    if result.returncode:
        raise ValueError(data.get("error", {}).get("message", "引擎执行失败"))
    return data


def main():
    sys.path.insert(0, str(TRAINER / "src"))
    from lp_service.agent.stdio import create_server
    from lp_service.paths import default_home

    parser = argparse.ArgumentParser(description="LP Agent MCP · stdio")
    parser.add_argument("mode", nargs="?", choices=["mcp"], help=argparse.SUPPRESS)
    parser.add_argument("--home", type=Path)
    parser.add_argument("--allow-write", action="store_true")
    args = parser.parse_args()
    if not PYTHON.is_file():
        parser.error("请先安装 LP-Trainer/.venv 训练环境")
    create_server(partial(invoke, args.home or default_home()), write=args.allow_write).run(transport="stdio")


if __name__ == "__main__":
    main()
