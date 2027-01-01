"""Offline environment report. Even a missing training dependency is diagnosable."""

import platform
import struct
import sys
from importlib import metadata
from pathlib import Path

from . import __version__
from .optimizer_spec import BNB_VERSION, bnb_version
from .runtime import offline

# Fallback for an unpacked source tree or an incomplete installation.
ESSENTIAL = ("torch", "transformers", "diffusers", "numpy", "pillow", "safetensors",
             "packaging", "jinja2", "tokenizers")


def _cuda():
    offline()
    import torch

    if not torch.cuda.is_available():
        return {"available": False}
    index = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(index)
    return {"available": True, "index": index, "name": torch.cuda.get_device_name(index),
            "cuda": torch.version.cuda, "capability": list(torch.cuda.get_device_capability(index)),
            "bf16": torch.cuda.is_bf16_supported(), "free_bytes": free, "total_bytes": total}


def diagnose(*, cuda=False):
    errors, warnings, versions = [], [], {}
    try:
        distribution = metadata.distribution("lp-trainer")
        installed = distribution.version
        requirements = distribution.requires or ()
        if installed != __version__:
            warnings.append(f"安装记录为 {installed}，当前执行源码为 {__version__}，请确认环境")
    except metadata.PackageNotFoundError:
        from .pins import managed

        installed, requirements = None, ()
        try:
            record = managed(Path(sys.prefix))
        except (OSError, ValueError):
            record = None
        if record:
            installed = record["engine"]
            if installed != __version__:
                warnings.append(f"独立环境安装时的引擎为 {installed}，当前源码为 {__version__}，请核对依赖")
        else:
            warnings.append("未检测到引擎安装记录，仅检查源码所需的主要依赖")
    for name in ESSENTIAL:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"缺少 {name}")
    if "packaging" in versions:
        from packaging.requirements import Requirement

        for req in map(Requirement, requirements):
            if req.marker and not req.marker.evaluate():
                continue
            name = req.name.lower()
            if name in versions and not req.specifier.contains(versions[name], prereleases=True):
                errors.append(f"{name} {versions[name]} 不满足 {req.specifier}")
    # Existing optimizers remain usable when upgrading an older checkout.
    bnb = bnb_version()
    if bnb:
        versions["bitsandbytes"] = bnb
    if bnb != BNB_VERSION:
        warnings.append(f"AdamW8bit 和 Lion8bit 需要 bitsandbytes=={BNB_VERSION}，其他优化器可独立使用")
    if not (3, 12) <= sys.version_info[:2] < (3, 14) or struct.calcsize("P") != 8:
        errors.append("需要 64 位 Python 3.12 或 3.13")
    if sys.platform not in ("win32", "linux") or sys.version_info[:2] != (3, 12):
        warnings.append("独立安装环境采用 Windows x64 或 Linux x86_64 和 Python 3.12")
    device = None
    if cuda and "torch" in versions:
        try:
            device = _cuda()
            if not device["available"]:
                errors.append("CUDA 不可用，请检查显卡驱动和 PyTorch 构建版本")
            elif not device["bf16"]:
                warnings.append("当前 GPU 不支持 BF16，请检查 training.precision")
        except (ImportError, OSError, RuntimeError, AssertionError) as exc:
            errors.append(f"CUDA 检查失败 {exc}")
    return {"ok": not errors, "engine_version": __version__, "installed_version": installed,
            "python": platform.python_version(), "executable": sys.executable,
            "platform": sys.platform, "dependencies": versions, "cuda_requested": cuda,
            "gpu": device, "errors": errors, "warnings": warnings}
