"""CUDA-only Linux bootstrap. Install and verify privately before publishing the project."""

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from lp_trainer import __version__
from lp_trainer.files import (
    UserError,
    empty_directory,
    exclusive_lock,
    fingerprint,
    plain_path,
)
from lp_trainer.pins import MANAGED, linux_packages
from provision.online import clear_downloads, packages, retrieve

PRODUCT = "LP-LatentPilot"
RUNTIME = Path("local/runtime")
PYTHON = RUNTIME / "bin/python3.12"


def notify(message):
    print(message, flush=True)


def arguments(argv):
    cli = argparse.ArgumentParser(prog=PRODUCT + ".run", allow_abbrev=False)
    cli.add_argument("--prefix", type=Path, default=Path.home() / PRODUCT)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--wheel-dir", type=Path)
    choice.add_argument("--official", action="store_true")
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--no-desktop", action="store_true")
    cli.add_argument("--start", action="store_true")
    return cli.parse_args(argv)


def check_driver():
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                text=True, capture_output=True, timeout=12, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise UserError("无法访问 NVIDIA 显卡。请检查 nvidia-smi、驱动和容器 GPU 映射。"
                        "仅预装 CUDA 环境可用 --prepare。") from exc
    versions = re.findall(r"^(\d+)\.", driver.stdout, re.MULTILINE)
    if not versions or min(map(int, versions)) < 580:
        raise UserError("CUDA 13.0 需要可见的 NVIDIA 显卡及 R580 或更高版本驱动，请先检查 nvidia-smi。")
    notify(f"NVIDIA 驱动 {driver.stdout.splitlines()[0]} · 检测到 {len(versions)} 张显卡")


def destination(path):
    path = plain_path(path.expanduser())
    if (path == path.parent or path.is_relative_to(ROOT) or any(ord(c) < 32 for c in str(path))
            or ":" in str(path) or (path.exists() and not empty_directory(path))):
        raise UserError("请选择新的安装目录或空目录。路径不能包含冒号或控制字符，已有文件不会被覆盖。")
    return path


@contextmanager
def download_cache(parent):
    folder = plain_path(parent / ".lp-latentpilot-cu130")
    folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise UserError(f"下载缓存需归当前用户独占，请检查权限 {folder}")
    # Keep the lock directory stable while discarding only verified downloads after a successful switch.
    with exclusive_lock(folder / "setup.lock"):
        yield folder / "wheels"


def wheel_list(directory, rows):
    directory = plain_path(directory.expanduser())
    if not directory.is_dir():
        raise UserError(f"依赖目录不可用 {directory}")
    lines = []
    for key, row in sorted(rows.items()):
        path = plain_path(directory / row["name"])
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise UserError(f"缺少匹配的 {key} 文件或长度不符 {path.name}")
        # pip validates even the offline wheels against the embedded lock before installation.
        lines.append(f"{path.as_uri()} --hash=sha256:{row['sha256']}")
    return "\n".join(lines) + "\n"


def run(stage, *args):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PIP_", "PYTHON"))}
    env.update(PIP_CONFIG_FILE=os.devnull, TMPDIR=str(stage.parent), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    try:
        process = subprocess.run([str(stage / PYTHON), "-I", "-B", "-X", "utf8", "-m", *args],
                                 cwd=stage, env=env, stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, encoding="utf8", errors="replace", check=False)
    except PermissionError as exc:
        raise UserError("安装分区需要允许执行文件，请检查挂载选项 noexec。") from exc
    if process.returncode:
        raise UserError(f"执行 {args[0]} 失败（{process.returncode}）\n"
                        + (process.stdout[-500:] + process.stderr[-1200:]).strip())
    return process.stdout


def provision(stage, directory, lock, rows, prepare):
    requirements = stage.parent / "wheels.txt"
    requirements.write_text(wheel_list(directory, rows), encoding="ascii")
    shutil.copytree(ROOT, stage, symlinks=True)
    stage.chmod(0o700)
    notify(f"正在校验并解压 {len(rows)} 个 CUDA 训练与服务依赖…")
    pip = ("pip", "--isolated", "--disable-pip-version-check", "--no-input")
    run(stage, *pip, "install", "--no-index", "--no-deps", "--no-cache-dir", "--no-compile",
        "--only-binary=:all:", "--require-hashes", "--root-user-action=ignore", "-r", str(requirements))
    run(stage, *pip, "check")
    runtime = stage / RUNTIME
    site = runtime / "lib/python3.12/site-packages"
    relative = os.path.relpath(stage / "LP-Trainer/src", site)
    (site / "lp-latentpilot.pth").write_text(relative + "\n", encoding="ascii")
    (runtime / MANAGED).write_text(json.dumps({
        "format": 1, "product": PRODUCT, "platform": "linux-x86_64", "engine": __version__,
        "backend": "cu130", "lock": fingerprint(lock),
    }), encoding="utf8")
    notify("正在验证 PyTorch、训练引擎、工作流服务和依赖版本…")
    run(stage, "lp_service.environment", "--verify")
    if not prepare:
        report = json.loads(run(stage, "lp_service.environment", "--cuda"))
        device = report.get("cuda") or {}
        if not report["ok"] or not device.get("available") or not str(device.get("cuda", "")).startswith("13.0"):
            raise UserError("CUDA 环境实测失败。请检查 GPU 挂载和驱动。\n" + "\n".join(report["errors"]))
        notify(f"CUDA {device['cuda']} · {device['name']}")


def install(options):
    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or Path(sys.executable).resolve() != ROOT / PYTHON):
        raise UserError("请通过 Linux x86_64 安装包执行，禁止安装到系统 Python。")
    target = destination(options.prefix)
    rows = linux_packages(ROOT / "LP-Trainer")
    lock = {key: row["version"] for key, row in rows.items()}
    packages(lock, rows)
    notify(f"{PRODUCT} {__version__} · Linux x86_64 · NVIDIA CUDA 13.0\n安装位置  {target}")
    if options.prepare:
        notify("仅预装 CUDA 环境。连接 NVIDIA 显卡后请执行 LP-LatentPilot --diagnose。")
    else:
        check_driver()
    target.parent.mkdir(parents=True, exist_ok=True)
    if options.wheel_dir:
        wheel_list(options.wheel_dir, rows)
    with download_cache(target.parent) as cache:
        destination(target)
        missing = 0 if options.wheel_dir else sum(r["bytes"] for r in rows.values()
                                                 if not (cache / r["name"]).is_file())
        free = shutil.disk_usage(target.parent).free
        if free < (8 << 30) + missing:
            raise UserError(f"安装分区空间不足。请预留 {(8 << 30) / 2**30 + missing / 2**30:.1f} GiB。")
        if not options.wheel_dir:
            notify(f"本次依赖总量 {sum(r['bytes'] for r in rows.values()) / 2**30:.2f} GiB · 可断点续传")
            retrieve(lock, cache, notify, rows, use_mirrors=not options.official)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".lp-stage-") as temp:
            stage = Path(temp) / PRODUCT
            provision(stage, options.wheel_dir or cache, lock, rows, options.prepare)
            # On Linux rename also rejects a target that became non-empty during the install.
            stage.rename(destination(target))
        if not options.wheel_dir:
            clear_downloads(cache, lock, notify, rows)
    return target


def main():
    options = arguments(sys.argv[1:])
    target = install(options)
    launcher = target / PRODUCT
    notify(f"安装成功。启动命令  {shlex.quote(str(launcher))}")
    if (not options.no_desktop and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
            and subprocess.call([str(launcher), "--shortcut"])):
        notify("应用菜单快捷方式未创建，仍可通过上面的命令启动。")
    if options.start:
        return subprocess.call([str(launcher)])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("已取消安装。重新执行相同命令可以继续下载。")
    except (OSError, ValueError) as exc:
        sys.exit(f"安装未完成  {exc}")
