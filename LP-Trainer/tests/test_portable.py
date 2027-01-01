"""Portable suite roots, offline upgrades and custom workspaces."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_trainer.files import UserError, exclusive_lock, read_json, sha256, write_json

try:
    from lp_service import assets, launcher, paths, workflow_location
    from lp_service.agent.workspace import Workspace
    from lp_service.cache_cleanup import Cleanup
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.portable import migrate
    from lp_service.resources import Roots
    from lp_service.storage import overview
    from lp_service.store import Store
    from lp_trainer.cli import parser
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


class PortableWorkspace(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.project = self.base / "便携 & 测试"
        self.canvas = self.project / "LP-Canvas" / "dist"
        self.canvas.mkdir(parents=True)
        trainer = self.project / "LP-Trainer"
        trainer.mkdir()
        (trainer / "pyproject.toml").touch()
        self.home = self.project / "user"
        self.enterContext(patch.object(paths, "__file__", str(trainer / "src/lp_service/paths.py")))

    def test_all_entry_points_and_custom_home(self):
        self.assertEqual(launcher.arguments([str(self.canvas)]).home, self.home)
        self.assertEqual(parser().parse_args(["serve"]).home, self.home)
        self.assertEqual(parser().parse_args(["agent", "roots"]).home, self.home)
        self.assertFalse(self.home.exists())
        custom = self.base / "custom" / "user"
        self.assertEqual(parser().parse_args(["serve", "--home", str(custom)]).home, custom)
        roots = Roots(custom)
        self.assertEqual(roots.default_cache("models"), custom / "cache/models")
        self.assertEqual(workflow_location.default_folder(custom, self.canvas), custom / "workflows")
        self.assertTrue((custom / "output").is_dir())
        self.assertFalse((self.project / "cache").exists())
        with patch.object(paths, "__file__", str(self.base / "site-packages/lp_service/paths.py")), \
             patch.object(paths.sys, "executable", str(self.base / "python")):
            self.assertEqual(paths.default_home(), Path.home() / ".lp-trainer")

    def test_setup_storage_is_explicit_and_identified_after_a_move(self):
        other = self.base / "自定义存储"
        other.mkdir()
        self.assertEqual(paths.choose_workspace(self.project, other), other)
        self.assertEqual(paths.choose_workspace(self.project, other), other)
        self.assertEqual(paths.default_home(), other)
        self.assertEqual(launcher.arguments([str(self.canvas)]).home, other)
        self.assertEqual(parser().parse_args(["agent", "roots"]).home, other)
        self.assertEqual(parser().parse_args(["serve"]).home, other)
        self.assertEqual(Roots(other).default_cache("models"), other / "cache/models")
        self.assertFalse(self.home.exists())
        moved = other.rename(self.base / "移动后")
        with self.assertRaises(UserError):
            paths.default_home()
        self.assertFalse(other.exists())
        other.mkdir()
        with self.assertRaises(UserError):
            paths.default_home()
        self.assertFalse(any(other.iterdir()))
        self.assertEqual(parser().parse_args(["doctor"]).command, "doctor")
        self.assertEqual(parser().parse_args(["serve", "--home", str(self.home)]).home, self.home)
        self.assertEqual(launcher.arguments([str(self.canvas), "--home", str(self.home)]).home, self.home)
        self.assertEqual(paths.choose_workspace(self.project, moved), moved)
        self.assertEqual(paths.default_home(), moved)
        with self.assertRaises(UserError):
            paths.choose_workspace(self.project, other)

    def test_setup_never_hides_a_previous_workspace_or_overwrites_a_directory(self):
        empty = self.base / "empty"
        empty.mkdir()
        for invalid in (Path("."), self.canvas, self.base, self.home):
            with self.assertRaises(UserError):
                paths.choose_workspace(self.project, invalid)
        self.home.mkdir()
        with self.assertRaises(UserError):
            paths.choose_workspace(self.project, empty)
        self.assertEqual(paths.default_home(), self.home)
        self.assertFalse(any(empty.iterdir()))

    def test_project_roots_survive_copy_without_retargeting_external_grants(self):
        roots = Roots(self.home)
        library = Library(Store(self.home), roots)
        self.assertEqual(library.workflows.root, self.project / "workflows")
        ref = roots.reference(self.project / "output", ("output",))
        external = self.base / "外部输出"
        external.mkdir()
        custom = roots.add("output", external)
        self.assertEqual(roots.default_cache("encoding"), self.project / "cache/encoding")
        self.assertEqual(Cleanup(library.store).base, self.project / "cache/encoding")
        (self.project / "cache/models").mkdir()
        (self.project / "cache/models/item").write_bytes(b"abcd")
        self.assertEqual(overview(roots, library.store)["groups"]["models"]["bytes"], 4)
        with self.assertRaises(Problem):
            workflow_location.change(library.workflows, self.project / "cache/flows",
                                     library.workflows.generation)
        other = self.base / "副本"
        shutil.copytree(self.project, other)
        with self.assertRaisesRegex(Problem, "项目位置已改变"):
            Workspace(other / "user")
        moved = Roots(other / "user")
        lib = Library(Store(moved.home), moved)
        self.assertEqual(lib.workflows.root, other / "workflows")
        self.assertEqual(moved.resolve(ref, ("output",)), other / "output")
        self.assertEqual(moved.resolve(custom, ("output",)), external)
        self.assertEqual(moved.default_cache("models"), other / "cache/models")
        self.assertEqual(Workspace(moved.home).library.workflows.root, other / "workflows")
        self.assertEqual(len(moved.items), 3)
        self.assertEqual(roots.resolve(ref, ("output",)), self.project / "output")
        self.assertFalse((self.home / "cache").exists())
        self.assertFalse((self.home / "output").exists())
        (other / "output").rmdir()
        reopened = Roots(other / "user")
        with self.assertRaises(Problem):
            reopened.resolve(ref, ("output",), must_exist=False)
        self.assertFalse((other / "output").exists())
        self.assertTrue((self.project / "output").is_dir())

    def test_rebuild_only_the_builtin_project_cache_after_removal(self):
        roots = Roots(self.home)
        cache = self.project / "cache"
        original = roots.reference(cache, ("cache",))
        external = self.base / "外部缓存"
        external.mkdir()
        ref = roots.add("cache", external)
        external.rmdir()
        cache.rmdir()
        # Read-only clients and workers cannot create a replacement directory.
        with self.assertRaises(Problem):
            Roots(self.home, existing=True).default_cache("encoding")
        self.assertFalse(cache.exists())
        reopened = Roots(self.home)
        self.assertEqual(reopened.resolve(original, ("cache",)), cache)
        self.assertEqual(reopened.default_cache("encoding"), cache / "encoding")
        self.assertEqual(reopened.items, roots.items)
        self.assertFalse(external.exists())
        with self.assertRaises(Problem):
            reopened.resolve(ref, ("cache",))

    def test_upgrade_copies_private_data_and_keeps_existing_references(self):
        source = self.base / "legacy"
        roots = Roots(source)
        store = Store(source)
        Library(store, roots)
        out = roots.reference(source / "output", ("output",))
        cache = roots.reference(source / "cache", ("cache",))
        model = self.base / "model"
        model.mkdir()
        ref = roots.add("models", model)
        for rel in ("drafts/unpublished", "desktop-webview/settings", "jobs/r/log", "output/run/weights",
                    "cache/encoding/key", "backups/test", "agent-history/one/1.json"):
            path = source / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"kept")
        (source / "canvas-instance.json").write_bytes(b"stale token")
        original = read_json(source / "resources.json")
        with exclusive_lock(source / "service.lock"), self.assertRaises(UserError):
            migrate(source, self.home)
        self.assertFalse(self.home.exists())
        migrate(source, self.home)
        new = Roots(self.home)
        Library(Store(self.home), new)
        agent = Workspace(self.home)
        self.assertEqual(agent.roots.resolve(out, ("output",)), self.project / "output")
        self.assertEqual(new.resolve(cache, ("cache",)), self.project / "cache")
        self.assertEqual(new.resolve(ref, ("models",)), model)
        self.assertEqual(new.add("output", self.project / "output"), out)
        self.assertNotEqual(new.add("output", source / "output"), out)
        self.assertEqual(read_json(source / "resources.json"), original)
        self.assertFalse((self.home / "canvas-instance.json").exists())
        for rel in ("drafts/unpublished", "desktop-webview/settings", "jobs/r/log", "output/run/weights",
                    "cache/encoding/key", "backups/test", "agent-history/one/1.json"):
            target = self.project if rel.startswith(("output/", "cache/")) else self.home
            self.assertEqual((target / rel).read_bytes(), (source / rel).read_bytes())
        with self.assertRaisesRegex(Problem, "覆盖"):
            migrate(source, self.home)

    def test_history_uses_copied_artifacts_and_preserves_snapshot_and_external_grants(self):
        source = self.base / "legacy"
        roots = Roots(source)
        store = Store(source)

        def completed(name, parent):
            parent.mkdir(parents=True, exist_ok=True)
            ref = roots.reference(parent, ("output",))
            flow = {"id": "demo", "nodes": [{"id": "sink", "kind": "output",
                                              "params": {"output.parent": ref}}]}
            record = dict(config={"output": {"parent": str(parent), "name": name},
                                  "runtime": {"device": "cpu"},
                                  "components": {"base_model": "model", "adapter": "lora"}},
                          identity={"engine": "mock"}, flow=flow, sources={"output.parent": "sink"},
                          target="train", plan={"total_steps": 1})
            key = store.enqueue(name, "hash", record)
            folder = parent / (name + "-001")
            (folder / "exports").mkdir(parents=True)
            write_json(folder / "resolved.json", {"run_id": key, "directory": str(folder)})
            file = folder / "exports/step.safetensors"
            file.write_bytes(b"fixture")
            item = {"id": "asset", "path": "exports/step.safetensors", "sha256": sha256(file), "bytes": 7}
            actor = store.claim(key)
            store.begin_stage(key, actor, "prepare", directory=str(folder))
            store.finish(key, actor, "succeeded", report={"exports": [item]})
            return key

        origin = source / "output"
        key = completed("demo", origin / "中文 子目录")
        explicit = origin / "independent"
        explicit.mkdir()
        roots.add("output", explicit)
        external = completed("custom", explicit)
        submitted = store.snapshot(key)
        migrate(source, self.home)
        for suite in (self.project, self.base / "copy"):
            if suite != self.project:
                shutil.copytree(self.project, suite)
            relocated = Store(Roots(suite / "user").home)
            folder = suite / "output/中文 子目录/demo-001"
            self.assertEqual(Path(relocated.get(key)["directory"]), folder)
            self.assertEqual(assets.source(relocated, key, "asset")[2], folder / "exports/step.safetensors")
            self.assertEqual(relocated.snapshot(key), submitted)
            self.assertEqual(assets.source(relocated, external, "asset")[2].parent.parent.parent, explicit)
        # A stale copy with a matching filename and bytes must not fall back to the old project.
        write_json(folder / "resolved.json", {"run_id": "another"})
        with self.assertRaisesRegex(Problem, "与原任务不匹配"):
            assets.source(relocated, key, "asset")
        self.assertEqual(assets.source(store, key, "asset")[2].parent.parent.parent, origin / "中文 子目录")

    def test_busy_queue_blocks_copy(self):
        source = self.base / "legacy"
        store = Store(Roots(source).home)
        store.enqueue("id", "hash", dict(config={"output": {"name": "demo"}, "runtime": {"device": "cpu"},
                                                "components": {"base_model": "model", "adapter": "lora"}},
                                         identity={"engine": "mock"}, flow={"id": "demo"}, target="train", plan={}))
        with self.assertRaisesRegex(Problem, "排队"):
            migrate(source, self.home)
        self.assertFalse(self.home.exists())
        self.assertEqual(store.active_count(), 1)
