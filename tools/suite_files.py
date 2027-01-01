"""Collect the public source tree without reading local data or requiring Git."""

import hashlib
import re
from pathlib import Path, PureWindowsPath

SUITE = "LP-Training-Suite"
ROOT = Path(__file__).resolve().parents[1]
PUBLIC = {
    ".": {"LP-Canvas", "LP-Trainer", "docs", "tools", "tests", ".github"},
    "LP-Canvas": {"docs", "public", "src", "tests", "tools"},
    "LP-Trainer": {"docs", "examples", "experiments", "licenses", "src", "tests", "tools"},
}
LOCAL = {
    "local",
    "_backups",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".uv-cache",
    "build",
    "dist",
    ".vscode",
    ".idea",
    "htmlcov",
    ".secrets",
    ".lp",
}
RUN_DATA = {
    "models",
    "datasets",
    "data",
    "cache",
    "runs",
    "logs",
    "output",
    "outputs",
    "checkpoints",
    "artifacts",
}
TEXT = {
    ".ts",
    ".js",
    ".mjs",
    ".vue",
    ".css",
    ".html",
    ".svg",
    ".py",
    ".ps1",
    ".sh",
    ".cmd",
    ".bat",
    ".toml",
    ".json",
    ".md",
    ".txt",
    ".yml",
    ".yaml",
    ".rst",
    ".ini",
}
LAUNCHER = "LP-Training-Suite.exe"
NATIVE_LAUNCHER = {
    "tools/launcher/" + source
    for source in ("windows.c", "desktop.hpp", "desktop.cpp", "close.cpp", "frame.cpp", "tray.cpp", "editor.cpp", "monitor.cpp", "summary.cpp", "localApi.hpp", "shutdown.cpp")
}
PUBLIC_FILES = {".gitignore", ".gitattributes", ".editorconfig", "LICENSE", "NOTICE", ".env.example"}
PRIVATE = re.compile(
    rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    rb"|(?:gh[pousr]_|github_pat_|hf_)[a-zA-Z0-9_]{24,}"
)
MAX_FILE = 4 * 1024 * 1024
MAX_SUM = 64 * 1024 * 1024


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ignored(name: str) -> bool:
    s = name.lower()
    return (
        s
        in {
            ".ds_store",
            "thumbs.db",
            ".coverage",
            ".netrc",
            ".npmrc",
            ".authinfo",
            "credentials.json",
            "secrets.json",
            "secrets.toml",
            "id_rsa",
            "id_ed25519",
        }
        or s.startswith(".credential")
        or (s.startswith(".env") and name != ".env.example")
        or ".local." in s
        or s.endswith(
            (".log", ".tmp", ".bak", ".tsbuildinfo", ".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx")
        )
    )


def private_dir(parent: str, name: str) -> bool:
    s = name.lower()
    return (
        s in LOCAL
        or s.startswith((".venv-", "torchinductor_"))
        or s.endswith(".egg-info")
        or (parent in PUBLIC and s in RUN_DATA)
    )


def validate_path(name: str) -> None:
    """Use portable relative paths, including when a snapshot is read on another OS."""
    parts = name.split("/")
    parent = "."
    for i, part in enumerate(parts):
        if (
            not part
            or part in {".", ".."}
            or part.casefold() == ".git"
            or re.search(r'[\x00-\x1f\\:*?"<>|]', part)
            or part.endswith((" ", "."))
            or PureWindowsPath(part).is_reserved()
        ):
            raise ValueError(f"不安全的相对路径 {name!r}")
        if i < len(parts) - 1:
            if (
                ignored(part)
                or private_dir(parent, part)
                or (parent in PUBLIC and part not in PUBLIC[parent])
            ):
                raise ValueError(f"未纳入源码范围的目录 {name}")
            parent = part if parent == "." else parent + "/" + part
    leaf = parts[-1]
    if (
        name.casefold() == "agents.md"
        or ignored(leaf)
        or (
            name not in NATIVE_LAUNCHER and leaf not in PUBLIC_FILES and Path(leaf).suffix.lower() not in TEXT
        )
    ):
        raise ValueError(f"不可归档的文件 {name}。本机文件请放入 local/，新源码类型请复核收集规则。")


def validate_bytes(name: str, value: bytes) -> None:
    if len(value) > MAX_FILE or b"\x00" in value or PRIVATE.search(value):
        raise ValueError(f"发现过大的文件、二进制内容或疑似密钥 {name}")
    try:
        value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"源码应使用 UTF-8，无法读取 {name}") from exc


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def collect(root: Path = ROOT) -> dict[str, bytes]:
    sources: dict[str, bytes] = {}
    seen = set()
    total = 0

    def scan(folder: Path):
        nonlocal total
        parent = folder.relative_to(root).as_posix()
        for p in sorted(folder.iterdir(), key=lambda s: s.name):
            if parent == "." and p.name.casefold() in {".git", "agents.md"}:
                continue
            if parent == "." and p.name.casefold() == LAUNCHER.casefold() and not is_link(p) and p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if private_dir(parent, p.name) or ignored(p.name):
                continue
            if is_link(p) or p.name.lower() == ".git":
                raise ValueError(f"源码中存在链接或嵌套仓库 {rel}")
            if p.is_dir():
                if parent in PUBLIC and p.name not in PUBLIC[parent]:
                    raise ValueError(f"请先确认新目录 {rel} 是否属于源码。临时文件请放到 local/。")
                scan(p)
                continue
            validate_path(rel)
            if not p.is_file() or rel.casefold() in seen:
                raise ValueError(f"文件类型或大小写冲突 {rel}")
            seen.add(rel.casefold())
            with p.open("rb") as stream:
                value = stream.read(MAX_FILE + 1)
            validate_bytes(rel, value)
            total += len(value)
            if total > MAX_SUM:
                raise ValueError("源码超过 64 MiB，请确认未混入数据或产物")
            sources[rel] = value

    scan(root)
    return sources
