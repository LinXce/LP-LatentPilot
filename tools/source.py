"""Install, launch and safely update a checkout or source archive of LP-LatentPilot."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
if __name__ == "__main__" and sys.version_info < (3, 12):
    sys.exit("LP-LatentPilot: Use Python 3.12 for source installation.")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import source_git
import source_setup as setup
from lp_service.paths import is_suite
from lp_trainer.files import UserError, plain_path
from provision import github, install, language, release, switch


def arguments(argv):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = cli.add_subparsers(dest="action", required=True)
    for name, desc in (("install", "Install from this source directory without pulling"),
                       ("update", "Prepare and fast-forward a clean Git checkout")):
        sub = subs.add_parser(name, help=desc, allow_abbrev=False)
        sub.add_argument("--renew-env", action="store_true", help="Prepare a new venv, keeping the previous one")
        option = sub.add_mutually_exclusive_group()
        option.add_argument("--official", action="store_true", help="Use official wheel sources only")
        option.add_argument("--wheel-dir", type=Path, help="Read verified CUDA wheels from this folder")
    subs.add_parser("check", help="Check Git updates without applying them")
    download = subs.add_parser("download", help="Download and verify a stable installer without running it")
    download.add_argument("--platform", choices=("windows", "linux"),
                          default="windows" if sys.platform == "win32" else "linux")
    download.add_argument("--output", type=Path, help="Destination directory, defaults to local/downloads")
    start = subs.add_parser("start", help="Start the local service and canvas")
    start.add_argument("--no-open", action="store_true")
    start.add_argument("--port", type=int, default=7357)
    return cli.parse_args(argv)


def source_root(root):
    root = plain_path(root)
    if (not is_suite(root) or not (root / "LP-Canvas/src").is_dir()
            or not (root / "tools/maintain.py").is_file()
            or any((root / key).exists() for key in (release.MANIFEST, switch.PENDING, "local/installer/kit.json"))):
        raise UserError("Use a separate source folder. Update an installed release from Settings instead.")
    return root


def start(project, args):
    python = plain_path(project / setup.ENV) / setup.PYTHON
    dist = plain_path(project / setup.DIST)
    if not python.is_file() or not (dist / "index.html").is_file():
        raise UserError("Run python tools/source.py install first.")
    if not 1 <= args.port <= 65535:
        raise UserError("Invalid port.")
    return subprocess.call([python, "-I", "-B", "-X", "utf8", "-m", "lp_trainer", "serve",
                            "--canvas", dist, "--port", str(args.port), *([] if args.no_open else ["--open"])],
                           cwd=project)


def execute(project, args):
    project = source_root(project)
    if args.action == "download":
        item = github.latest(args.platform)
        if item is None:
            raise UserError(f"No stable {args.platform} installer published yet. {github.PAGE}")
        target = github.download(item, args.output or project / "local/downloads")
        print(f"{target}\nSHA-256  {item.digest}")
        return 0
    if args.action == "start":
        return start(project, args)
    plan = None
    if args.action in ("check", "update"):
        plan = source_git.inspect(project)
        print(f"{plan.branch}: {plan.head[:12]} -> {plan.target[:12]} ({plan.count} changed files)")
        if args.action == "check":
            return 0
        if plan.head == plan.target:
            if not args.renew_env:
                return 0
            plan = None
    if sys.version_info[:2] != (3, 12):
        raise UserError("Use Python 3.12 to install from source.")
    language.select(language.default())
    with install.maintenance(project), tempfile.TemporaryDirectory(
        dir=project / "local", prefix="source-stage-", ignore_cleanup_errors=True
    ) as tmp:
        work = Path(tmp)
        old = setup.dist_state(project / setup.DIST)
        src = source_git.checkout_candidate(project, plan, work) if plan else project
        source_root(src)
        env = setup.environment(project, src, work, args)
        canvas = setup.canvas(src, work, old)
        with setup.activate(project, {setup.ENV: env, setup.DIST: canvas}, old):
            if plan:
                source_git.apply(project, plan)
    print("Ready. To launch: python tools/source.py start")
    return 0


def main(argv=None):
    try:
        return execute(ROOT, arguments(argv))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"LP-LatentPilot: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
