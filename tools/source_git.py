"""Fetch and fast-forward a source checkout without ever stashing or discarding edits."""

import os
import re
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

from lp_trainer.files import UserError, plain_path
from suite_files import MAX_FILE, MAX_SUM, validate_path


@dataclass(frozen=True)
class Plan:
    branch: str
    head: str
    target: str
    count: int


def _git(root, *args, stdin=None, allow=(0,)):
    if any(os.environ.get(k) for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")):
        raise UserError("Unset Git directory and index overrides before updating this checkout.")
    process = subprocess.run(
        ["git", "-c", "core.quotepath=false", "-c", "core.fsmonitor=false", *args],
        cwd=root, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"},
        input=stdin, capture_output=True, timeout=180,
    )
    if process.returncode not in allow:
        raise UserError(f"Git {args[0]} failed. " + process.stderr.decode("utf8", "replace")[-600:].strip())
    return process.stdout.decode("utf8").rstrip("\n")


def _paths(value):
    return [p for p in value.split("\0") if p]


def _preview(paths):
    return ", ".join(ascii(p) if not p.isprintable() else p for p in paths[:5])


def _clean(root):
    if not (root / ".git").exists():
        raise UserError("Source ZIP without Git history. Extract the new version in a separate directory.")
    if Path(_git(root, "rev-parse", "--show-toplevel")).resolve() != root.resolve():
        raise UserError("This is not the root of the source checkout.")
    gitdir = Path(_git(root, "rev-parse", "--absolute-git-dir"))
    if any((gitdir / key).exists() for key in ("index.lock", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD",
                                              "rebase-apply", "rebase-merge", "sequencer", "BISECT_LOG")):
        raise UserError("Finish the other Git operation before updating.")
    branch = _git(root, "symbolic-ref", "-q", "--short", "HEAD", allow=(0, 1))
    if not branch or _git(root, "for-each-ref", "--format=%(upstream)", "refs/heads/" + branch) != "refs/remotes/origin/main":
        raise UserError("Use a branch tracking origin/main. Detached or custom branches need manual review.")
    # Hidden changes must not be treated as clean, even if 'git status' is empty.
    hidden = [entry[2:] for entry in _paths(_git(root, "ls-files", "-v", "-z")) if entry[:1] != "H"]
    if hidden:
        raise UserError("Hidden, sparse or unmerged index entries. Check: " + _preview(hidden))
    status = _paths(_git(root, "status", "--porcelain=v1", "--untracked-files=no", "--ignore-submodules=none",
                         "--no-renames", "-z"))
    if status:
        raise UserError("Local changes detected. Keep your edits on a personal branch and update a clean main. "
                        "Nothing was stashed. " + _preview(status))
    return branch, _git(root, "rev-parse", "--verify", "HEAD")


def _changes(root, head, target):
    diff = _paths(_git(root, "diff", "--no-renames", "--no-abbrev", "--raw", "-z", head, target, "--"))
    added = []
    tracked = {}
    for row, name in zip(diff[::2], diff[1::2], strict=True):
        before, after, old, _, code = row.removeprefix(":").split()
        if code not in ("A", "M", "D") or {before, after} - {"000000", "100644", "100755"}:
            raise UserError(f"Unsupported file change: {name}")
        validate_path(name)
        # Never walk through user symlinks or junctions, including a broken link.
        dest = plain_path(root / name)
        if code == "A":
            if dest.exists() or any(p.exists() and not p.is_dir() for p in dest.parents):
                raise UserError(f"Untracked or ignored file would be overwritten: {name}")
            added.append(name)
        else:
            if not dest.is_file():
                raise UserError(f"Tracked file is no longer present: {name}")
            tracked[name] = old
    if tracked:
        # Re-read just the files that would be replaced or removed. A tool can
        # preserve size and mtime, leaving Git's cached stat information unchanged.
        hashes = _git(root, "hash-object", "--stdin-paths", stdin=("\n".join(tracked) + "\n").encode())
        for (name, expected), actual in zip(tracked.items(), hashes.splitlines(), strict=True):
            if actual != expected:
                raise UserError(f"Local changes detected in {name}. Update cancelled.")
    if added:
        ignored = _paths(_git(root, "check-ignore", "--no-index", "-z", "--stdin", allow=(0, 1),
                              stdin=("\0".join(added) + "\0").encode()))
        if ignored:
            raise UserError("New upstream paths are ignored locally: " + _preview(ignored))
    return len(diff) // 2


def inspect(root):
    branch, head = _clean(root)
    # No pull, auto-stash, branch switch, reset, clean or submodule updates.
    _git(root, "fetch", "--no-tags", "--no-recurse-submodules", "--no-write-fetch-head",
         "origin", "refs/heads/main:refs/remotes/origin/main")
    target = _git(root, "rev-parse", "--verify", "refs/remotes/origin/main^{commit}")
    if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", target):
        raise UserError("Invalid upstream revision.")
    if target != head and _git(root, "merge-base", head, target, allow=(0, 1)) != head:
        raise UserError("Local commits or diverged history. Review origin/main manually. No files were replaced.")
    return Plan(branch, head, target, _changes(root, head, target))


def checkout_candidate(root, plan, work):
    """Read the exact reviewed tree. Never check out a second branch over the live application."""
    archive = work / "candidate.zip"
    _git(root, "archive", "--format=zip", "--output=" + str(archive), plan.target)
    candidate = work / "candidate"
    with zipfile.ZipFile(archive) as z:
        if z.comment != plan.target.encode() or sum(f.file_size for f in z.infolist()) > MAX_SUM:
            raise UserError("Invalid or oversized source tree.")
        seen = set()
        for f in z.infolist():
            if f.is_dir():
                continue
            name = f.filename
            validate_path(name)
            if (f.file_size > MAX_FILE or f.orig_filename != name or name.casefold() in seen
                    or (f.external_attr >> 16) & 0o170000 not in (0, 0o100000)):
                raise UserError(f"Invalid source entry: {name}")
            seen.add(name.casefold())
            dest = candidate / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(z.read(f))
    return candidate


def apply(root, plan):
    if (_clean(root) != (plan.branch, plan.head)
            or _git(root, "rev-parse", "refs/remotes/origin/main") != plan.target):
        raise UserError("The checkout changed during preparation. Check again.")
    _changes(root, plan.head, plan.target)
    _git(root, "merge", "--ff-only", "--no-autostash", "--no-overwrite-ignore", "--no-edit", plan.target)
