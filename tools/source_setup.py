"""Prepare a source installation off to the side. Only swap verified generated directories."""

import json
import os
import platform
import shutil
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from build_assets import CANVAS_INPUTS, source_digest
from lp_trainer.files import UserError, plain_path, read_json, sha256
from lp_trainer.pins import linux_packages, pins
from provision import language, online

ENV = "LP-Trainer/.venv"
DIST = "LP-Canvas/dist"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"
RECEIPT = ".lp-build.json"


def _run(args, cwd, *, capture=False):
    return subprocess.run(args, cwd=cwd, check=True, stdout=subprocess.PIPE if capture else None,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
                               "TRANSFORMERS_OFFLINE": "1", "UV_NO_PROGRESS": "1"}).stdout


def dependencies(src):
    if platform.machine().lower() not in {"amd64", "x86_64"} or sys.maxsize < 2**32:
        raise UserError("Use an x64 Python installation.")
    if sys.platform == "linux":
        rows = linux_packages(src / "LP-Trainer")
        lock = {name: row["version"] for name, row in rows.items()}
    elif sys.platform == "win32":
        rows = src / "tools/provision/windows-wheels.json"
        lock = pins(src / "LP-Trainer")
    else:
        raise UserError("Source setup supports Windows x64 and Linux x86_64 with NVIDIA CUDA.")
    return lock, online.packages(lock, rows)


def _new_env(project, work, lock, rows, args):
    """Build a fresh relocatable venv. Never run a package manager inside an existing venv."""
    uv = shutil.which("uv")
    if not uv:
        raise UserError("Install uv and retry. No existing environment was modified.")
    target = work / "venv"
    python = target / PYTHON
    _run([uv, "venv", "--no-project", "--relocatable", "--python", sys.executable, target], work)
    cache = args.wheel_dir or plain_path(project / "local/source-wheels")
    if not args.wheel_dir:
        online.retrieve(lock, cache, lambda msg: print(language.show(msg), flush=True), rows,
                        use_mirrors=not args.official)
    requirements = work / "wheels.txt"
    requirements.write_text(online.wheel_list(cache, rows), encoding="ascii")
    command = [uv, "--offline", "--no-config", "--no-cache", "pip", "install", "--python", python,
               "--no-index", "--no-deps"]
    _run([*command, "--require-hashes", "--only-binary", ":all:", "-r", requirements], work)
    # Point editable imports at the permanent checkout, never a disposable candidate directory.
    _run([*command, "--no-build-isolation", "--editable", project / "LP-Trainer"], work)
    _run([uv, "--offline", "--no-config", "pip", "check", "--python", python], work)
    return target


_PROBE = """
import json,sys
from importlib import metadata
from pathlib import Path
src,root=map(Path,sys.argv[1:3])
assert sys.version_info[:2]==(3,12) and sys.prefix!=sys.base_prefix
from importlib.util import find_spec
spec=find_spec("lp_trainer")
if not spec or Path(spec.origin).resolve()!=(root/"LP-Trainer/src/lp_trainer/__init__.py").resolve():
    raise SystemExit("The environment is not bound to this checkout. Use install --renew-env.")
lock=json.loads(sys.argv[3])
different=[]
for key,version in lock.items():
    try:
        if metadata.version(key)==version: continue
    except metadata.PackageNotFoundError:
        pass
    different.append(key)
if different:
    raise SystemExit("Dependency mismatch: "+", ".join(different[:6])+". Re-run with --renew-env.")
sys.path.insert(0,str(src/"LP-Trainer/src"))
from lp_service.catalog import snapshot
if json.loads(json.dumps(snapshot()))!=json.loads((src/"LP-Canvas/src/catalog.json").read_bytes()):
    raise SystemExit("The engine and canvas catalogs do not match.")
"""


def environment(project, src, work, args):
    lock, rows = dependencies(src)
    current = plain_path(project / ENV)
    if current.exists() and not (current / "pyvenv.cfg").is_file():
        raise UserError(f"Unrecognized directory: {current}. Move it aside before installing.")
    if args.renew_env and Path(sys.executable).absolute().is_relative_to(current):
        raise UserError("Run --renew-env with a Python interpreter outside LP-Trainer/.venv.")
    replace = args.renew_env or not current.exists()
    env = _new_env(project, work, lock, rows, args) if replace else current
    if not (env / PYTHON).is_file():
        raise UserError("Missing environment interpreter. Re-run with --renew-env.")
    _run([env / PYTHON, "-I", "-B", "-X", "utf8", "-c", _PROBE, src, project, json.dumps(lock)], work)
    return env if replace else None


def dist_state(folder):
    """Return verified inputs and receipt digest. Never overwrite a hand-edited or unknown dist."""
    folder = plain_path(folder)
    if not folder.exists():
        return None
    if not folder.is_dir():
        raise UserError(f"Not a directory: {folder}")
    if not any(folder.iterdir()):
        return ("", "")
    stamp = plain_path(folder / RECEIPT)
    if not stamp.is_file() or stamp.stat().st_size > 65536:
        raise UserError(f"Unrecognized build. Move {folder} aside and try again.")
    record = read_json(stamp)
    files = {}
    for path in folder.rglob("*"):
        plain_path(path)
        if path != stamp and not path.is_dir():
            if not path.is_file():
                raise UserError(f"Unexpected build entry: {path}")
            files[path.relative_to(folder).as_posix()] = sha256(path)
    if (files != record.get("files") or not {"index.html", "monitor.html"} <= files.keys()
            or not isinstance(record.get("source"), str)):
        raise UserError(f"Local changes in {folder}. Move this directory aside before rebuilding.")
    return record["source"], sha256(stamp)


def _files(frontend, folders):
    for name in folders:
        for path in plain_path(frontend / name).rglob("*"):
            if plain_path(path).is_file():
                yield path.relative_to(frontend).as_posix()


def canvas(src, work, old):
    frontend = src / "LP-Canvas"
    # Match the desktop packager's receipt. When it matches, skip staging,
    # including unrelated manuals, tests, npm and the documentation generator.
    names = CANVAS_INPUTS.union(_files(frontend, ("src", "public")))
    inputs = source_digest({"LP-Canvas/" + name: plain_path(frontend / name).read_bytes() for name in names})
    if old and old[0] == inputs:
        return None
    node, npm = shutil.which("node"), shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if not node or not npm:
        raise UserError("Install Node.js 22.18+ with npm before building the canvas.")
    version = _run([node, "-p", "process.versions.node"], work, capture=True).decode().strip()
    if tuple(map(int, version.split(".")[:2])) < (22, 18):
        raise UserError("Node.js 22.18 or later is required.")
    # npm ci and prebuild must not write to developers' node_modules or manuals.
    copy = work / "web"
    copy.mkdir()
    names.update(_files(frontend, ("tools", "tests", "docs")))
    names.add("tsconfig.json")
    for name in names:
        dest = copy / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(plain_path(frontend / name), dest)
    _run([npm, "ci", "--ignore-scripts", "--no-audit", "--no-fund", "--prefer-offline"], copy)
    _run([npm, "run", "build"], copy)
    dist = copy / "dist"
    result = dist_state(dist)
    if not result or result[0] != inputs:
        raise UserError("The new canvas does not match the source files.")
    return dist


@contextmanager
def activate(project, replacements, old):
    """Rollback generated folders if the final Git recheck or fast-forward fails."""
    backup = plain_path(project / "local/source-backups" / uuid.uuid4().hex)
    changed = []
    if dist_state(project / DIST) != old:
        raise UserError("Canvas files changed during setup. Try again.")
    try:
        for key in (ENV, DIST):
            new = replacements.get(key)
            if new is None:
                continue
            dest = plain_path(project / key)
            saved = backup / dest.name
            if dest.exists():
                saved.parent.mkdir(exist_ok=True, parents=True)
                dest.rename(saved)
            changed.append((new, dest, saved))
            new.rename(dest)
        yield
    except BaseException:
        for new, dest, saved in reversed(changed):
            if not new.exists() and dest.exists():
                dest.rename(new)
            if saved.exists():
                saved.rename(dest)
        raise
    if backup.exists():
        print(f"Previous environment or canvas: {backup}")
