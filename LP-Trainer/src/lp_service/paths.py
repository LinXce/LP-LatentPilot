"""One local layout for the desktop, server, Agent and its isolated workers."""

import sys
from pathlib import Path


def is_suite(folder: Path) -> bool:
    return (folder / "LP-Trainer" / "pyproject.toml").is_file() and (folder / "LP-Canvas").is_dir()


def default_home() -> Path:
    # Editable source, a wheel in the suite venv, or the isolated MCP bridge.
    # Never infer a workspace from the shell's current working directory.
    for origin in (Path(__file__), Path(sys.executable)):
        for parent in origin.absolute().parents:
            if parent == parent.parent / "LP-Trainer" and is_suite(parent.parent):
                return parent.parent / "user"
    return Path.home() / ".lp-trainer"


def data_root(home: Path) -> Path:
    """Custom --home directories keep their private output, cache and workflows."""
    return home.parent if home == home.parent / "user" and is_suite(home.parent) else home
