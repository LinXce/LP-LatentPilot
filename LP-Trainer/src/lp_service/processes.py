"""Isolated children never inherit an interactive window, caller cwd or stdin."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from lp_trainer.files import lock_held, plain_path


def job(home, key):
    return plain_path(home / "jobs" / key)


def locks(device):
    if device not in ("cpu", "cuda"):
        raise ValueError("不支持此设备")
    root = plain_path(Path(tempfile.gettempdir()) / "lp-trainer" / "devices")
    root.mkdir(parents=True, exist_ok=True)
    return root / (device + ".owner.lock"), root / (device + ".worker.lock")


def occupied(device):
    return any(lock_held(p) for p in locks(device))


def spawn(module, home, key, actor, log, *, stage="", token="", pipe=False):
    child = [sys.executable, "-I", "-B", "-u", "-X", "utf8", "-m", "lp_service." + module, str(home), key]
    if stage:
        child.append(stage)
    env = {**os.environ, "LP_ACTOR": actor, "LP_STAGE_TOKEN": token}
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen(
        child,
        cwd=home,
        stdin=subprocess.PIPE if pipe else subprocess.DEVNULL,
        stdout=subprocess.PIPE if pipe else log,
        stderr=log if pipe else subprocess.STDOUT,
        env=env,
        close_fds=True,
        start_new_session=os.name != "nt",
        creationflags=flags,
    )
