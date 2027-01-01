"""Exercise the Linux distribution on the build host without installing any packages."""

import hashlib
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import build_linux
from linux import installer, launch
from lp_service import picker, workflow_shell
from lp_trainer import pins
from lp_trainer.files import UserError, fingerprint
from provision import online
from provision.online import packages


class LinuxDistribution(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.trainer = ROOT / "LP-Trainer"

    def test_only_cuda_lock_and_full_metadata(self):
        manifest = json.loads((ROOT / "tools/linux/wheels.json").read_bytes())
        self.assertEqual(set(manifest), {"target", "format", "python", "cu130"})
        rows = pins.linux_packages(self.trainer)
        lock = {k: v["version"] for k, v in rows.items()}
        self.assertEqual(packages(lock, rows), rows)
        self.assertTrue(lock["torch"].endswith("+cu130"))
        self.assertNotIn("colorama", lock)
        for key, version in pins.pins(self.trainer).items():
            if key != "colorama":
                self.assertEqual(lock[key], version)
        record = {"engine": "0.5.0", "platform": "linux-x86_64", "format": 1,
                  "lock": fingerprint(lock), "product": "LP-LatentPilot", "backend": "cu130"}
        (self.work / pins.MANAGED).write_text(json.dumps(record), encoding="utf8")
        with patch.object(pins, "installed", side_effect=lock.get):
            status = pins.summary(self.trainer, self.work)
            self.assertTrue(status["managed"])
            self.assertFalse(status["differences"])
            self.assertFalse(status["lock_changed"])
            lock["torch"] = "0"
            self.assertEqual(pins.summary(self.trainer, self.work)["differences"][0]["package"], "torch")

    def test_payload_offset_integrity_and_privacy(self):
        sources = {key: b"file" for key in build_linux.REQUIRED}
        sources.update({"tools/linux/launch.sh": b"#!/bin/sh\r\n", "user/private.json": b"private",
                        "LP-Trainer/local/xx.py": b"private", "LP-Trainer/src/lp_service/foo.py": b"ok",
                        "tools/provision/windows-wheels.json": b"private", "LP-LatentPilot.exe": b"private"})
        files = build_linux.application(sources)
        self.assertNotIn(b"private", files.values())
        self.assertEqual(files["LP-LatentPilot"], b"#!/bin/sh\n")
        header = (ROOT / "tools/linux/header.sh").read_bytes()
        raw = build_linux.installer(header, files, b"runtime")
        self.assertEqual(raw, build_linux.installer(header, files, b"runtime"))
        offset = int(re.search(rb"tail -c \+(\d+)", raw)[1]) - 1
        self.assertTrue(raw[:offset].endswith(b"exit 0\n"))
        self.assertIn(hashlib.sha256(raw[offset:]).hexdigest().encode(), raw[:offset])
        with tarfile.open(fileobj=io.BytesIO(raw[offset:]), mode="r:gz") as archive:
            self.assertEqual(archive.extractfile("python.tar.gz").read(), b"runtime")
            self.assertEqual(archive.getmember("app/LP-LatentPilot").mode, 0o755)
            self.assertTrue(all(item.isfile() and ".." not in Path(item.name).parts for item in archive))
        with self.assertRaises(ValueError):
            build_linux.installer(b"missing", files, b"x")

    def test_driver_missing_old_and_ready(self):
        with patch("subprocess.run", side_effect=FileNotFoundError()), self.assertRaisesRegex(UserError, "nvidia-smi"):
            installer.check_driver()
        for value in ("", "579.01\n", "unrecognized"):
            with patch("subprocess.run", return_value=SimpleNamespace(stdout=value)), self.assertRaises(UserError):
                installer.check_driver()
        with patch("subprocess.run", return_value=SimpleNamespace(stdout="580.10\n580.10\n")), \
                patch.object(installer, "notify") as notice:
            installer.check_driver()
            self.assertIn("2 张显卡", notice.call_args.args[0])

    def test_python_reuse_is_offline_and_pinned_to_the_current_lock(self):
        runtime = b"verified archive"
        record = json.loads((ROOT / "tools/linux/wheels.json").read_bytes())["python"]
        record.update(size=len(runtime), digest="sha256:" + hashlib.sha256(runtime).hexdigest())
        original = self.work / "old.run"
        header = (ROOT / "tools/linux/header.sh").read_bytes()
        raw = build_linux.installer(header, {"never-used.txt": b"ignored"}, runtime)
        original.write_bytes(raw)
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")), \
                patch("subprocess.run", side_effect=AssertionError("execution")):
            self.assertEqual(build_linux.python_archive(original, record), runtime)
            self.assertEqual(list(self.work.iterdir()), [original])
            self.assertEqual(original.read_bytes(), raw)
            original.write_bytes(build_linux.installer(header, {}, runtime[::-1]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build_linux.python_archive(original, record)
            original.write_bytes(raw[:-8])
            with self.assertRaisesRegex(ValueError, "校验失败"):
                build_linux.python_archive(original, record)
            original.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "无法识别"):
                build_linux.python_archive(original, record)

    def test_wheel_directory_requires_explicit_hash_and_exact_size(self):
        row = {"name": "test+cu130.whl", "bytes": 4, "sha256": "0" * 64}
        directory = self.work / "新 路径"
        directory.mkdir()
        path = directory / row["name"]
        for data in (None, b"hi"):
            if data:
                path.write_bytes(data)
            with self.assertRaisesRegex(UserError, "缺少匹配"):
                installer.wheel_list(directory, {"test": row})
        path.write_bytes(b"abcd")
        line = installer.wheel_list(directory, {"test": row})
        self.assertEqual(line, path.as_uri() + " --hash=sha256:" + "0" * 64 + "\n")
        self.assertEqual(path.read_bytes(), b"abcd")

    def test_shortcut_quoting_and_unrelated_file_protection(self):
        with patch.dict(os.environ, {"XDG_DATA_HOME": str(self.work)}), patch("builtins.print"):
            target = self.work / "Team 测试 10% $LP"
            launch.shortcut(target)
            dest = self.work / "applications/lp-latentpilot.desktop"
            self.assertIn('10%% ' + '\\\\' + '$LP', dest.read_text(encoding="utf8"))
            launch.shortcut(self.work)
            self.assertNotIn('10%%', dest.read_text(encoding="utf8"))
            dest.write_text("unrelated", encoding="utf8")
            with self.assertRaises(UserError):
                launch.shortcut(self.work)
            self.assertEqual(dest.read_text(encoding="utf8"), "unrelated")

    def test_mirror_default_and_official_source_both_use_the_same_pinned_wheel(self):
        row = pins.linux_packages(self.trainer)["idna"]
        lock = {"idna": row["version"]}
        for mode in ({}, {"use_mirrors": False}):
            with patch.object(online, "fetch") as fetch:
                online.retrieve(lock, self.work, lambda _: None, {"idna": row}, **mode)
                self.assertEqual(fetch.call_args.args[:4], (row["url"], self.work / row["name"],
                                                            row["bytes"], row["sha256"]))
                self.assertEqual(fetch.call_args.kwargs["use_mirrors"], mode.get("use_mirrors", True))

    def test_staging_uses_relative_paths_and_requires_cuda_unless_preparing(self):
        app = self.work / "fake application"
        site = installer.RUNTIME / "lib/python3.12/site-packages"
        (app / site).mkdir(parents=True)
        (app / "LP-Trainer/src").mkdir(parents=True)
        wheel = self.work / "test.whl"
        wheel.write_bytes(b"data")
        rows = {"test": {"name": wheel.name, "bytes": 4, "sha256": hashlib.sha256(b"data").hexdigest()}}
        for name, ready, prepare in (("valid", True, False), ("reject", False, False), ("preload", False, True),
                                     ("wrong-engine", True, True)):
            report = {"ok": ready, "cuda": {"available": ready, "cuda": "13.0", "name": "test"}, "errors": []}
            verify = {"ok": True, "lock": {"managed": True},
                      "engine_version": "old" if name == "wrong-engine" else installer.__version__}
            stage = self.work / name
            with (patch.object(installer, "ROOT", app), patch.object(installer, "notify"),
                  patch.object(installer, "run", side_effect=["", "", json.dumps(verify), json.dumps(report)]) as run):
                if name == "wrong-engine":
                    with self.assertRaisesRegex(UserError, "依赖检查"):
                        installer.provision(stage, self.work, {"test": "1.0"}, rows, prepare)
                    self.assertEqual(run.call_count, 3)
                    continue
                if ready or prepare:
                    installer.provision(stage, self.work, {"test": "1.0"}, rows, prepare)
                else:
                    with self.assertRaisesRegex(UserError, "CUDA"):
                        installer.provision(stage, self.work, {"test": "1.0"}, rows, prepare)
                self.assertTrue({"--no-index", "--no-deps", "--require-hashes"} <= set(run.call_args_list[0].args))
                self.assertEqual(run.call_args_list[1].args[-1], "check")
                self.assertEqual(run.call_args_list[2].args[-1], "--verify")
                self.assertEqual(run.call_args.args[-1], "--verify" if prepare else "--cuda")
                line = (stage / site / "lp-latentpilot.pth").read_text(encoding="ascii").strip()
                self.assertFalse(Path(line).is_absolute())
                self.assertEqual((stage / site / line).resolve(), stage / "LP-Trainer/src")
                self.assertEqual(pins.managed(stage / installer.RUNTIME)["backend"], "cu130")

    def test_stop_never_sends_jobs_or_targets_foreign_instance(self):
        args = SimpleNamespace(port=7357, home=self.work)
        for instance in ("ours", "other"):
            conn = MagicMock()
            response = MagicMock(status=200)
            response.read.return_value = json.dumps({"instance": instance, "api": 1, "token": "token"})
            conn.getresponse.side_effect = [response, MagicMock(status=409)]
            with patch("http.client.HTTPConnection", return_value=conn), self.assertRaises(UserError):
                launch.stop_idle(args, "ours")
            if instance == "other":
                self.assertEqual(conn.request.call_count, 1)
            else:
                self.assertEqual(conn.request.call_count, 2)
                request = conn.request.call_args.args
                self.assertEqual(request[:2], ("POST", "/api/v1/service/shutdown"))
                self.assertEqual(json.loads(request[2]), {"confirm": True, "ids": [], "queued": 0})
            conn.close.assert_called_once()

    def test_headless_has_no_directory_picker(self):
        with patch.object(sys, "platform", "linux"), patch.dict(os.environ, {}, clear=True), \
                patch("shutil.which", return_value="/usr/bin/zenity"):
            self.assertFalse(picker.available())
            self.assertFalse(workflow_shell.available())
            os.environ["WAYLAND_DISPLAY"] = "wayland-0"
            self.assertTrue(picker.available())
            os.environ["DBUS_SESSION_BUS_ADDRESS"] = "test"
            self.assertTrue(workflow_shell.available())
            with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="/a\x1f/b c\n")), \
                    patch("builtins.print") as result:
                picker._linux_picker("/usr/bin/zenity", "models_many")
                self.assertEqual(json.loads(result.call_args.args[0]), ["/a", "/b c"])
            with patch("subprocess.run") as command:
                path = self.work / "workflow ' new.json"
                workflow_shell.reveal(path)
                self.assertIn(f"['{path.as_uri()}']", command.call_args.args[0])
                self.assertFalse(command.call_args.kwargs.get("shell"))
