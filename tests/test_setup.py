"""Exercise trusted-source packaging and transactional repair using tiny local files."""

import hashlib
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import build_portable  # noqa: E402
import setup as bootstrap  # noqa: E402
from provision import actions, bundle, install, inventory, online  # noqa: E402

from lp_service import environment, paths  # noqa: E402
from lp_trainer.files import UserError, exclusive_lock, fingerprint, sha256, write_json  # noqa: E402
from lp_trainer.pins import MANAGED, pins, runtime_busy, using_runtime  # noqa: E402


def row(data):
    return [len(data), hashlib.sha256(data).hexdigest()]


class Provision(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.project = self.work / "本地项目"
        self.local = self.project / "local"
        self.trainer = self.project / "LP-Trainer"
        self.trainer.mkdir(parents=True)
        (self.trainer / "pyproject.toml").touch()
        (self.project / "LP-Canvas").mkdir()
        self.runtime = self.local / "runtime"
        self.kit = self.local / "installer"
        self.kit.mkdir(parents=True)
        self.data = b"verified"
        self.index = {"name/dep.py": row(self.data)}
        self.lock = {"torch": "1.0"}
        self.enterContext(patch.object(bootstrap, "ROOT", self.project))

    def managed(self):
        self.runtime.mkdir()
        write_json(self.runtime / MANAGED, {"product": "LP-LatentPilot", "format": 1,
                                            "engine": "0.5.0", "lock": fingerprint(self.lock)})
        (self.runtime / "working").touch()

    def test_unsafe_paths_duplicate_names_and_lies_about_sizes(self):
        for name in ("", "../file", "c:file", r"a\b", "/abs", "con.txt", "folder/./f", "x:y", "a//b", "b."):
            with self.subTest(name=name), self.assertRaises(UserError):
                inventory.relative(name)
        for index in ({"a": row(b""), "A": row(b"")}, {"a": [-1, "a" * 64]}, {"a": row(b"123")}, {}):
            with self.assertRaises(UserError):
                inventory.validate_index(index, limit=2)
        for data in (self.data + b"x", self.data[1:], b"abcdefgh"):
            with self.assertRaises(UserError):
                inventory.transfer(io.BytesIO(data), io.BytesIO(), row(self.data), "fixture")

    def test_manifest_and_archive_are_bound_to_lock_and_verified(self):
        (self.kit / "python").mkdir()
        (self.kit / "python" / inventory.PTH).write_bytes(inventory.BOOT_PATH.encode("ascii"))
        write_json(self.kit / bundle.INDEX, self.index)
        file = self.kit / bundle.ARCHIVE
        with zipfile.ZipFile(file, "x") as z:
            z.writestr("name/dep.py", self.data)
        meta = {"format": 1, "target": "cp312-win-amd64", "lock": fingerprint(self.lock),
                "python": {"python.exe": row(b"fake")}, "index": sha256(self.kit / bundle.INDEX),
                "archive": sha256(file)}
        write_json(self.kit / bundle.MANIFEST, meta)
        _, index = bundle.indexes(self.kit, self.lock)
        bundle.unpack(self.kit, self.work / "good", index, lambda _: None)
        self.assertEqual((self.work / "good/name/dep.py").read_bytes(), self.data)
        with self.assertRaises(UserError):
            bundle.indexes(self.kit, {})
        with zipfile.ZipFile(file, "a") as z:
            z.writestr("../outside", b"bad")
        with self.assertRaises(UserError):
            bundle.indexes(self.kit, self.lock)
        with self.assertRaises(UserError):
            bundle.unpack(self.kit, self.work / "bad", index, lambda _: None)
        self.assertFalse((self.work / "outside").exists())
        write_json(self.kit / bundle.INDEX, {"other": row(self.data)})
        with self.assertRaisesRegex(UserError, "清单"):
            bundle.indexes(self.kit, self.lock)

    def test_never_switch_or_fall_back_after_bad_offline_install(self):
        self.managed()
        for name in (bundle.ARCHIVE, bundle.MANIFEST):
            (self.kit / name).touch()
        with patch.object(install, "platform_check"), patch.object(online, "download") as net, \
                patch.object(install, "_populate", side_effect=UserError("校验失败")), \
                self.assertRaises(UserError):
            bootstrap.main(["--install"])
        net.assert_not_called()
        self.assertTrue((self.runtime / "working").exists())
        self.assertFalse(list(self.local.glob("setup-*")))
        with self.assertRaises(UserError), patch.object(bootstrap, "install", side_effect=AssertionError()):
            (self.kit / bundle.ARCHIVE).unlink()
            bootstrap.main(["--install"])

    def test_portable_check_reads_but_never_stages_and_streaming_pack_refuses_corruption(self):
        (self.kit / "python").mkdir()
        (self.kit / "python" / inventory.PTH).write_bytes(inventory.BOOT_PATH.encode("ascii"))
        (self.kit / "python/python.exe").write_bytes(b"fake")
        write_json(self.kit / bundle.INDEX, self.index)
        archive = self.kit / bundle.ARCHIVE
        with zipfile.ZipFile(archive, "x") as sample:
            sample.writestr("name/dep.py", self.data)
        meta = {"format": 1, "target": "cp312-win-amd64", "lock": fingerprint(self.lock),
                "python": {"python.exe": row(b"fake")}, "index": sha256(self.kit / bundle.INDEX),
                "archive": sha256(archive)}
        write_json(self.kit / bundle.MANIFEST, meta)
        self.enterContext(patch.object(build_portable, "platform_check"))
        self.enterContext(patch.object(build_portable, "pins", return_value=self.lock))
        self.enterContext(patch.object(build_portable.online, "packages"))
        self.enterContext(patch.object(build_portable, "payload", return_value=({"README.md": b"fixture"}, "0.3.7")))
        self.enterContext(patch.object(bundle, "prepare", side_effect=AssertionError("no runtime build")))
        with patch.object(build_portable, "pack", side_effect=AssertionError("no outputs")):
            result = build_portable.check_inputs(kit=self.kit)
            self.assertEqual(result["dependency_bytes"], len(self.data))
            self.assertEqual(result["bootstrap_python_bytes"], 4)
            self.assertEqual(build_portable.check_inputs(kit=self.kit, offline=False)["dependency_bytes"], 0)

        def fake_bytes():
            # In-memory format fixture only, no application, executable or output file.
            data = io.BytesIO()
            build_portable.pack(data, self.kit)
            return data.getvalue()

        sample = fake_bytes()
        self.assertEqual(fake_bytes(), sample)
        with zipfile.ZipFile(io.BytesIO(sample)) as files:
            raw = files.read("LP-LatentPilot/local/installer/dependencies.zip")
            self.assertEqual(raw, archive.read_bytes())
        archive.write_bytes(archive.read_bytes()[::-1])
        with self.assertRaisesRegex(UserError, "离线依赖包校验失败"):
            build_portable.check_inputs(kit=self.kit)
        with self.assertRaisesRegex(UserError, "文件校验不通过"):
            fake_bytes()
        (self.kit / "python/python.exe").write_bytes(b"bad!")
        with self.assertRaisesRegex(UserError, "文件校验不通过"):
            build_portable.check_inputs(kit=self.kit, offline=False)

    def test_replace_failure_restores_the_original_environment(self):
        self.managed()
        with self.assertRaises(OSError):
            install._switch(self.local / "missing", self.runtime)
        self.assertTrue((self.runtime / "working").is_file())
        stage = self.work / "replacement"
        stage.mkdir()
        (stage / "fresh").touch()
        backup = install._switch(stage, self.runtime)
        self.assertTrue((backup / "working").is_file())
        self.assertTrue((self.runtime / "fresh").is_file())
        with self.assertRaises(UserError):
            install._switch(backup, self.runtime)

    def test_maintenance_excludes_active_workspaces_and_live_commands(self):
        self.managed()
        home = self.project / "user"
        home.mkdir()
        with exclusive_lock(home / "service.lock"), self.assertRaises(UserError), install.maintenance(self.project):
            self.fail("busy workspace")
        with patch.object(sys, "prefix", str(self.runtime)):
            with using_runtime(), using_runtime():
                self.assertTrue(runtime_busy(self.project))
                with self.assertRaises(UserError), install.maintenance(self.project):
                    self.fail("active command")
            self.assertFalse(runtime_busy(self.project))
            with install.maintenance(self.project), patch("lp_trainer.pins.time.sleep"), \
                    self.assertRaises(UserError), using_runtime():
                self.fail("installation in progress")

    def test_explicit_online_download_only_requests_pinned_wheels(self):
        wheels = self.work / "Lib/ensurepip/_bundled"
        wheels.mkdir(parents=True)
        (wheels / "pip-test.whl").touch()
        lock = pins(ROOT / "LP-Trainer")
        records = {k: dict(r, bytes=1) for k, r in online.packages(lock).items()}

        def write_fixture(url, file, *_args, **_kwargs):
            file.write_bytes(b"x")
            return file

        with patch.object(sys, "base_prefix", str(self.work)), \
                patch.dict(os.environ, PIP_INDEX_URL="private", PYTHONPATH="private"), \
                patch.object(online, "fetch", side_effect=write_fixture) as fetch, \
                patch.object(online.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            online.download(lock, self.work, lambda _: None, manifest=records)
        run.assert_called_once()
        self.assertTrue(all(call.kwargs["use_mirrors"] for call in fetch.call_args_list))
        self.assertEqual({k: row["version"] for k, row in records.items()}, lock)
        self.assertEqual({(r["url"], r["name"], r["bytes"], r["sha256"]) for r in records.values()},
                         {(a.args[0], a.args[1].name, *a.args[2:4]) for a in fetch.call_args_list})
        args = run.call_args.args[0]
        for flag in ("--isolated", "--no-index", "--only-binary=:all:", "--no-deps", "--require-hashes"):
            self.assertIn(flag, args)
        self.assertNotIn("PIP_INDEX_URL", run.call_args.kwargs["env"])
        self.assertNotIn("PYTHONPATH", run.call_args.kwargs["env"])
        self.assertEqual([arg for arg in args if arg.endswith(".whl")], [str(wheels / "pip-test.whl")])
        requirements = Path(args[args.index("-r") + 1])
        self.assertEqual(requirements.read_text(encoding="ascii").splitlines(),
                         [f"{(self.work / 'downloads' / r['name']).as_uri()} --hash=sha256:{r['sha256']}"
                          for _, r in sorted(records.items())])

    def test_export_is_exclusive_and_display_omits_unsafe_messages(self):
        path = self.work / "report.json"
        actions.export_report(path, {"version": 1})
        old = path.read_bytes()
        with self.assertRaises(FileExistsError):
            actions.export_report(path, {"version": 2})
        self.assertEqual(path.read_bytes(), old)
        for value in ("path /users/private", "me@example.org", "private\nline"):
            self.assertNotIn(value, environment._message(value))

    def test_only_verified_private_wheel_entries_are_moved(self):
        staging = self.work / "pip"
        source = staging / "name/dep.py"
        source.parent.mkdir(parents=True)
        extra = staging / "ignored.pth"
        extra.write_text("unlisted")
        for bad in (b"", b"x" * len(self.data)):
            source.write_bytes(bad)
            with self.assertRaises(UserError):
                inventory.copy_files(staging, self.runtime, self.index, from_scratch=True)
            self.assertEqual(source.read_bytes(), bad)
        source.write_bytes(self.data)
        duplicate = self.work / "another"
        duplicate.hardlink_to(source)
        with self.assertRaises(UserError):
            inventory.copy_files(staging, self.runtime, self.index, from_scratch=True)
        duplicate.unlink()
        dest = self.runtime / "name/dep.py"
        dest.write_bytes(b"keep")
        with self.assertRaises(UserError):
            inventory.copy_files(staging, self.runtime, self.index, from_scratch=True)
        self.assertEqual(dest.read_bytes(), b"keep")
        dest.unlink()
        inventory.copy_files(staging, self.runtime, self.index, from_scratch=True)
        self.assertEqual(dest.read_bytes(), self.data)
        self.assertFalse(source.exists())
        self.assertTrue(extra.exists())
        self.assertFalse((self.runtime / extra.name).exists())

    def test_rename_denied_falls_back_to_an_exclusive_verified_copy(self):
        staging = self.work / "pip"
        source = staging / "name/dep.py"
        source.parent.mkdir(parents=True)
        source.write_bytes(self.data)
        with patch.object(Path, "rename", side_effect=PermissionError):
            inventory.copy_files(staging, self.runtime, self.index, from_scratch=True)
        self.assertEqual((self.runtime / "name/dep.py").read_bytes(), self.data)
        self.assertEqual(source.read_bytes(), self.data)

    @unittest.skipUnless(sys.platform == "win32", "Windows embedded pip")
    def test_real_pip_rechecks_the_cache_just_before_installing(self):
        pip, = (Path(sys.base_prefix) / "Lib/ensurepip/_bundled").glob("pip-*.whl")
        scratch = self.work / "中文 安装 #100% {0}"
        cache = scratch / "downloads"
        cache.mkdir(parents=True)
        wheel = cache / pip.name
        data = pip.read_bytes()
        wheel.write_bytes(data)
        lock = {"pip": pip.name.split("-")[1]}
        rows = {"pip": dict(name=pip.name, version=lock["pip"], bytes=len(data), sha256=sha256(wheel),
                            url=f"https://files.pythonhosted.org/packages/{pip.name}")}
        with patch("provision.downloads.request", side_effect=AssertionError("network is disabled")):
            site = online.download(lock, scratch, lambda _: None, manifest=rows)
        self.assertIn("pip/__init__.py", inventory.wheel_index(site, lock))
        wheel.write_bytes(b"x" + data[1:])
        second = self.work / "second"
        second.mkdir()
        with patch.object(online, "fetch", return_value=wheel), self.assertRaisesRegex(UserError, "固定依赖安装失败"):
            online.download(lock, second, lambda _: None, manifest=rows, cache=cache)
        self.assertFalse((second / "packages/pip/__init__.py").exists())

    def test_local_storage_and_maintenance_fail_closed(self):
        location = self.work / "存储"
        location.mkdir()
        actions.storage(self.project, location)
        gone = location.rename(self.work / "找回")
        location.mkdir()
        with self.assertRaisesRegex(UserError, "原存储"):
            actions.storage(self.project, location)
        self.assertFalse(any(location.iterdir()))
        self.assertEqual(actions.storage(self.project, gone), gone)
        self.assertEqual(paths.workspace(self.project), gone)
        with patch.object(paths, "suite_root", return_value=self.project), \
                install.maintenance(self.project), self.assertRaises(UserError):
            paths.check_ready()

    def test_package_selection_is_explicit(self):
        for path in ("user/sessions.json", "LP-Trainer/local/model.json", "output/weights.safetensors",
                     "LP-Canvas/src/catalog.json", "LP-Trainer/.venv/Lib/extra.py", "local/runtime/python.exe",
                     "LP-Trainer/experiments/cache/test.md", "LP-Trainer/experiments/training.json",
                     "LP-Canvas/docs/联调与复查.md", "LP-Trainer/experiments/0.4.33-自动批次.md",
                     "LP-Trainer/docs/13-双项目开发与验收.md", "LP-Canvas/docs/交互性能-1.0.0.md"):
            self.assertFalse(build_portable.include(path))
        for path in ("tools/setup.py", "LP-Trainer/src/lp_trainer/models/catalog.json",
                     "LP-Trainer/src/lp_service/pinyin.json", "tools/provision/install.py",
                     "LP-Trainer/tools/compare_runs.py", "LP-Trainer/docs/08-LoKr训练.md",
                     "LP-Canvas/docs/用户节点手册.md", "LP-Trainer/docs/14-安装与迁移.md"):
            self.assertTrue(build_portable.include(path))
