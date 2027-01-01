"""Explicit wheel-only installation. Never fall back from an offline error to the network."""

import os
import subprocess
import sys
from pathlib import Path

from lp_trainer.files import UserError

from .inventory import checked

PYPI = "https://pypi.org/simple"
TORCH = "https://download.pytorch.org/whl/cu130"
_RUN = "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"


def download(lock, folder: Path, notify):
    wheels = Path(sys.base_prefix) / "Lib/ensurepip/_bundled"
    candidates = list(wheels.glob("pip-*.whl"))
    if len(candidates) != 1:
        raise UserError("当前 Python 未附带 pip，请使用离线整合包")
    wheel = checked(wheels, candidates[0].name)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "PYTHON"))}
    env.update(PIP_CONFIG_FILE=os.devnull, TEMP=str(folder), TMP=str(folder))
    target = folder / "packages"
    for source, label, packages in (
        (TORCH, "PyTorch CUDA 13.0", ["torch"]),
        (PYPI, "训练与服务依赖", [key for key in lock if key != "torch"]),
    ):
        notify(f"从 {source} 下载 {label}，共 {len(packages)} 项")
        args = [sys.executable, "-I", "-B", "-X", "utf8", "-c", _RUN, str(wheel),
                "--isolated", "--disable-pip-version-check", "--no-input", "install",
                "--target", str(target), "--index-url", source, "--no-compile", "--no-deps",
                "--no-cache-dir", "--only-binary=:all:", "--retries=2", "--timeout=60",
                *(f"{key}=={lock[key]}" for key in packages)]
        process = subprocess.run(args, cwd=folder, env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if process.returncode:
            raise UserError(f"{label} 安装失败。请检查网络、可用空间和固定版本，或使用完整离线包。")
    return target
