"""Use only disposable Git histories. No network, device, package manager or real user files."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import source
import source_git
import source_setup as setup
from lp_service.paths import installation_kind
from lp_trainer.files import UserError, exclusive_lock, sha256
from lp_trainer.pins import runtime_busy, using_runtime
from provision import install


def write(folder, name, data=""):
    path = folder / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(data, encoding="utf-8")
    return path


def build(folder, data="old"):
    rows = {k: sha256(write(folder, k, data)) for k in ("index.html", "monitor.html")}
    write(folder, setup.RECEIPT, json.dumps({"files": rows, "source": data}))
    return folder


def project(folder):
    for name in ("LP-Trainer/pyproject.toml", "LP-Canvas/src/app.ts", "tools/maintain.py", "tools/source.py"):
        write(folder, name, "old")
    write(folder, ".gitignore", "local/\nuser/\nworkflows/\ncache/\noutput/\ndist/\n.venv/\n*.local.ts\n")
    return folder


class Installation(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.app = project(self.work / "我的训练器")

    def test_zip_uses_installer_without_git_and_does_not_touch_user_data(self):
        self.assertEqual(installation_kind(self.app), "source")
        files = [write(self.app, name, "mine") for name in
                 ("user/settings.json", "workflows/a.json", "output/a.txt", "cache/test")]
        with patch.object(setup, "environment", return_value=None), \
                patch.object(setup, "canvas", side_effect=lambda src, work, old: build(work / "dist")), \
                patch.object(source_git, "_git", side_effect=AssertionError("git")):
            self.assertEqual(source.execute(self.app, source.arguments(["install"])), 0)
        self.assertTrue(all(p.read_text() == "mine" for p in files))
        with self.assertRaisesRegex(UserError, "Source ZIP"):
            source.execute(self.app, source.arguments(["update"]))
        write(self.app, "suite.json", "{}")
        with self.assertRaisesRegex(UserError, "separate"):
            source.execute(self.app, source.arguments(["install"]))

    def test_custom_workspace_or_active_worker_blocks_setup(self):
        pins = self.app / "LP-Trainer/src/lp_trainer/pins.py"
        with patch("lp_trainer.pins.__file__", str(pins)):
            with using_runtime():
                self.assertTrue(runtime_busy(self.app))
                with self.assertRaises(UserError), install.maintenance(self.app):
                    self.fail("active source worker")
            self.assertFalse(runtime_busy(self.app))
            with install.maintenance(self.app), patch("lp_trainer.pins.time.sleep"), self.assertRaises(UserError), using_runtime():
                self.fail("active setup")
        lock = write(self.app, "user/service.lock")
        with exclusive_lock(lock), self.assertRaises(UserError), install.maintenance(self.app):
            self.fail("active service")

    def test_generated_folders_restore_together_on_error(self):
        before = build(self.app / setup.DIST)
        write(self.app / setup.ENV, "user-extension.txt", "keep")
        new = {setup.DIST: build(self.work / "web", "new"), setup.ENV: self.work / "env"}
        write(new[setup.ENV], "pyvenv.cfg")
        with self.assertRaises(KeyboardInterrupt), setup.activate(self.app, new, setup.dist_state(before)):
            self.assertEqual((before / "index.html").read_text(), "new")
            raise KeyboardInterrupt
        self.assertEqual((before / "index.html").read_text(), "old")
        self.assertEqual((self.app / setup.ENV / "user-extension.txt").read_text(), "keep")

    def test_current_canvas_reuse_skips_staging_and_package_manager(self):
        for name in setup.CANVAS_INPUTS:
            write(self.app / "LP-Canvas", name, "config")
        files = {path.relative_to(self.app).as_posix(): path.read_bytes()
                 for path in (self.app / "LP-Canvas").rglob("*") if path.is_file()}
        before = (setup.source_digest(files), "stamp")
        with patch.object(setup, "_run", side_effect=AssertionError("package manager")):
            self.assertIsNone(setup.canvas(self.app, self.work, before))
        self.assertFalse((self.work / "web").exists())

    def test_modified_or_unmanaged_build_is_never_cleared(self):
        folder = self.app / setup.DIST
        write(folder, "index.html", "mine")
        with self.assertRaisesRegex(UserError, "Unrecognized"):
            setup.dist_state(folder)
        old = setup.dist_state(build(folder))
        write(folder, "asset.js", "mine")
        with self.assertRaisesRegex(UserError, "Local changes"), setup.activate(self.app, {}, old):
            self.fail("unexpected file")
        self.assertEqual((folder / "asset.js").read_text(), "mine")
        (folder / "asset.js").unlink()
        write(folder, "index.html", "mine")
        with self.assertRaisesRegex(UserError, "Local changes"):
            setup.dist_state(folder)

    def test_release_download_does_not_launch_or_touch_source(self):
        with patch.object(source.github, "latest", return_value=None), patch.object(source.github, "download") as get:
            with self.assertRaisesRegex(UserError, "No stable"):
                source.execute(self.app, source.arguments(["download", "--platform", "linux"]))
            get.assert_not_called()
        self.assertFalse((self.app / "local").exists())


@unittest.skipUnless(shutil.which("git"), "Git required")
class SourceUpdate(unittest.TestCase):
    def git(self, folder, *args):
        return subprocess.run(["git", "-c", "user.name=Local Test", "-c", "user.email=local@example.invalid",
                               "-c", "commit.gpgsign=false", *args], cwd=folder, capture_output=True,
                              check=True, text=True, encoding="utf-8").stdout.strip()

    def commit(self, folder):
        self.git(folder, "add", "-A", "-f", "--", "LP-Canvas", "LP-Trainer", "tools", ".gitignore")
        self.git(folder, "commit", "-qm", "fixture")
        return self.git(folder, "rev-parse", "HEAD")

    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.upstream = project(self.work / "upstream")
        self.git(self.upstream, "init", "-q", "-b", "main")
        self.start = self.commit(self.upstream)
        self.app = self.work / "训练 & edits"
        self.git(self.work, "clone", "--quiet", "--no-local", str(self.upstream), str(self.app))
        self.file = "LP-Canvas/src/app.ts"
        write(self.upstream, self.file, "new")
        self.end = self.commit(self.upstream)
        self.enterContext(patch.object(setup, "environment", return_value=None))

    def unchanged(self, content="old"):
        self.assertEqual(self.git(self.app, "rev-parse", "HEAD"), self.start)
        self.assertEqual((self.app / self.file).read_text(), content)
        self.assertEqual(self.git(self.app, "stash", "list"), "")

    def test_check_then_fast_forward_keeps_local_and_ignored_files(self):
        self.assertEqual(installation_kind(self.app), "git")
        extras = [write(self.app, p, "mine") for p in
                  ("user/config.json", "workflows/one.json", "output/ours", "cache/file", "LP-Canvas/src/extra.ts")]
        self.assertEqual(source.execute(self.app, source.arguments(["check"])), 0)
        self.unchanged()
        before = build(self.app / setup.DIST)

        def canvas(src, work, old):
            self.assertEqual((src / self.file).read_text(), "new")
            self.unchanged()
            return build(work / "new", "new")

        with patch.object(setup, "canvas", side_effect=canvas):
            self.assertEqual(source.execute(self.app, source.arguments(["update"])), 0)
        self.assertEqual((before / "index.html").read_text(), "new")
        self.assertTrue(all(p.read_text() == "mine" for p in extras))
        self.assertEqual(self.git(self.app, "rev-parse", "HEAD"), self.end)
        self.assertEqual((self.app / self.file).read_text(), "new")
        self.assertEqual(self.git(self.app, "rev-list", "--count", "HEAD"), "2")
        self.assertEqual(source.execute(self.app, source.arguments(["update"])), 0)

    def test_explicit_environment_renewal_even_when_up_to_date(self):
        self.git(self.app, "fetch", "origin")
        self.git(self.app, "merge", "--ff-only", "origin/main")
        with patch.object(setup, "canvas", return_value=None), patch.object(source_git, "apply") as apply:
            self.assertEqual(source.execute(self.app, source.arguments(["update", "--renew-env"])), 0)
            setup.environment.assert_called_once()
            self.assertTrue(setup.environment.call_args.args[-1].renew_env)
            apply.assert_not_called()

    def test_unstaged_staged_and_hidden_edits_stop_before_fetch(self):
        write(self.app, self.file, "mine")
        self.git(self.app, "config", "merge.autostash", "true")
        for mode in ("normal", "assume-unchanged", "skip-worktree", "staged"):
            if mode == "staged":
                self.git(self.app, "add", self.file)
            elif mode != "normal":
                self.git(self.app, "update-index", "--" + mode, self.file)
            with self.subTest(mode=mode), self.assertRaises(UserError):
                source_git.inspect(self.app)
            self.unchanged("mine")
            if mode in ("assume-unchanged", "skip-worktree"):
                self.git(self.app, "update-index", "--no-" + mode, self.file)
        self.assertEqual(self.git(self.app, "rev-parse", "origin/main"), self.start)
        self.assertEqual(self.git(self.app, "show", ":" + self.file), "mine")

    def test_same_size_and_mtime_do_not_bypass_content_check(self):
        self.git(self.app, "fetch", "origin")
        item = self.app / self.file
        stamp = item.stat()
        item.write_bytes(b"own")
        os.utime(item, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with self.assertRaisesRegex(UserError, "Local changes"):
            source_git._changes(self.app, self.start, self.end)
        self.unchanged("own")

    def test_local_commit_is_not_rebased_or_merged(self):
        write(self.app, self.file, "own branch")
        own = self.commit(self.app)
        with self.assertRaisesRegex(UserError, "diverged"):
            source_git.inspect(self.app)
        self.assertEqual(self.git(self.app, "rev-parse", "HEAD"), own)
        self.assertEqual((self.app / self.file).read_text(), "own branch")

    def test_untracked_file_and_ignored_collision(self):
        name = "LP-Canvas/src/options.ts"
        write(self.upstream, name, "upstream")
        self.commit(self.upstream)
        path = write(self.app, name, "local")
        for ignored in (False, True):
            if ignored:
                write(self.app, ".git/info/exclude", "/" + name + "\n")
            with self.assertRaisesRegex(UserError, "overwritten"):
                source_git.inspect(self.app)
            self.unchanged()
            self.assertEqual(path.read_text(), "local")

    def test_new_ignored_path_and_private_subtree_blocked_even_if_empty(self):
        write(self.upstream, "LP-Canvas/src/extra.local.ts", "ignored")
        self.commit(self.upstream)
        with self.assertRaises(ValueError):
            source_git.inspect(self.app)
        self.unchanged()

    def test_new_edit_during_build_restores_previous_canvas(self):
        before = build(self.app / setup.DIST)

        def edit(src, work, old):
            write(self.app, self.file, "in progress")
            return build(work / "replacement", "replacement")

        with patch.object(setup, "canvas", side_effect=edit), self.assertRaisesRegex(UserError, "Local changes"):
            source.execute(self.app, source.arguments(["update"]))
        self.unchanged("in progress")
        self.assertEqual((before / "index.html").read_text(), "old")

    def test_failed_build_or_unsupported_target_leaves_prior_tree(self):
        before = build(self.app / setup.DIST)
        with patch.object(setup, "canvas", side_effect=ValueError("build failed")), self.assertRaisesRegex(ValueError, "build failed"):
            source.execute(self.app, source.arguments(["update"]))
        self.unchanged()
        self.assertEqual((before / "index.html").read_text(), "old")
        self.git(self.app, "checkout", "--detach", "--quiet")
        with self.assertRaisesRegex(UserError, "tracking"):
            source_git.inspect(self.app)
        self.unchanged()
