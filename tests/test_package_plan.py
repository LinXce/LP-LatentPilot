"""Exercise package selection and receipts without building any release artifact."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import build_assets  # noqa: E402
import build_light  # noqa: E402
import build_linux  # noqa: E402
from provision import inventory, release  # noqa: E402
from suite_files import collect, digest  # noqa: E402

from lp_trainer import __version__  # noqa: E402
from lp_trainer.files import UserError  # noqa: E402


class CanvasReceipt(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.dist = self.root / "LP-Canvas/dist"
        (self.dist / "assets").mkdir(parents=True)
        self.table = {"LP-Canvas/src/app.ts": b"source", "LP-Canvas/README.md": b"docs"}
        files = {}
        for entry in ("index", "monitor"):
            files[f"{entry}.html"] = f'<script src="./assets/{entry}-ok.js"></script>'.encode()
            files[f"assets/{entry}-ok.js"] = f"'0.3.7';'{__version__}'".encode()
        for name in ("mark.svg", "inspector-idle.png"):
            key = "LP-Canvas/public/" + name
            files[name] = self.table[key] = (ROOT / key).read_bytes()
        for name, data in files.items():
            (self.dist / name).write_bytes(data)
        self.stamp = self.dist / ".lp-build.json"
        self.stamp.write_text(json.dumps({"source": build_assets.source_digest(self.table),
                                          "files": {name: digest(data) for name, data in files.items()}}))
        self.enterContext(patch.object(build_assets, "check", return_value={"canvas": "0.3.7", "trainer": __version__}))

    def test_stale_inputs_and_changed_code_cannot_be_hidden_by_timestamps(self):
        self.table["LP-Canvas/README.md"] = b"new docs"
        files, version = build_assets.canvas(self.table, self.root)
        self.assertEqual(version, "0.3.7")
        self.assertEqual(len(files), 6)
        self.assertNotIn("LP-Canvas/dist/.lp-build.json", files)
        for key in ("src/app.ts", "public/new.svg", "tools/build.mjs", "tools/catalogPlugin.ts",
                    "package-lock.json", "vite.config.ts", "monitor.html", "index.html"):
            with self.subTest(key=key), self.assertRaisesRegex(UserError, "重新构建"):
                build_assets.canvas({**self.table, "LP-Canvas/" + key: b"changed"}, self.root)
        path = self.dist / "assets/monitor-ok.js"
        old = path.stat()
        path.write_bytes(path.read_bytes() + b"// changed")
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        with self.assertRaisesRegex(UserError, "清单"):
            build_assets.canvas(self.table, self.root)

    def test_missing_or_damaged_receipt_stops_both_builders(self):
        for body in (None, b"[]", b"not valid", b"x" * 16385):
            with self.subTest(body_len=len(body or b"")), self.assertRaisesRegex(UserError, "重新构建"):
                if body is None:
                    self.stamp.unlink()
                else:
                    self.stamp.write_bytes(body)
                build_assets.canvas(self.table, self.root)


class BootstrapImports(unittest.TestCase):
    def test_setup_does_not_depend_on_training_packages_or_unlisted_source_modules(self):
        sources = collect()
        platforms = [
            ("linux", build_linux.application(sources), ["tools/linux/installer.py"], "Prepare the CUDA runtime"),
        ]
        if sys.platform == "win32":
            windows = {name: content for name, content in sources.items() if release.include(name)}
            platforms.append(("windows", windows, ["tools/setup.py", "--package", "stub.exe"], "Install in an empty"))
        for platform, entries, cli, expected in platforms:
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as folder:
                # Stage only application Python sources, no interpreter, weights or runnable package.
                root = Path(folder).resolve()
                for name, data in entries.items():
                    if name.endswith(".py"):
                        file = root / name
                        file.parent.mkdir(parents=True, exist_ok=True)
                        file.write_bytes(data)
                proc = subprocess.run(
                    [sys.executable, "-B", "-I", "-S", "-X", "utf8", *cli, "--lang", "en", "--help"],
                    cwd=root, capture_output=True, encoding="utf8", timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(expected, proc.stdout)
                self.assertIn("--official", proc.stdout)
                self.assertNotIn("stub.exe", proc.stdout)
                self.assertFalse((root / "local").exists())


class PackageSelection(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.platform = self.enterContext(patch.object(build_light, "platform_check"))
        self.installer = self.enterContext(patch.object(build_light, "make_installer"))
        self.update = self.enterContext(patch.object(build_light, "make_update"))
        self.enterContext(patch.object(build_light.bundle, "prepare", side_effect=AssertionError("no installer")))
        self.python = self.enterContext(patch.object(inventory, "python_index", side_effect=AssertionError("no kit")))
        files = {item: b"tiny" for item in release._REQUIRED | release._UPDATER}
        self.enterContext(patch.object(build_light, "payload", return_value=(files, "0.3.7")))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_requires_target_and_check_creates_nothing(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_light.main([])
        with patch.dict(os.environ, {"WINDIR": "missing"}):
            build_light.main(["--target", "update", "--check", "--output", str(self.root / "unused")])
        self.assertEqual(list(self.root.iterdir()), [])
        self.installer.assert_not_called()
        self.update.assert_not_called()
        self.python.assert_not_called()
        self.platform.assert_not_called()

    def test_update_uses_only_application_files_and_preserves_bilingual_notes(self):
        with patch.dict(os.environ, {"WINDIR": "missing"}):
            build_light.build(self.root / "only", 5, "介绍 ", " Summary", target="update", check_only=False)
        self.installer.assert_not_called()
        self.python.assert_not_called()
        self.update.assert_called_once()
        files, meta, _ = self.update.call_args.args
        self.assertEqual(set(files), set(meta["sha256"]))
        self.assertEqual((meta["notes"], meta["notes_en"]), ("介绍", "Summary"))
        self.assertTrue(all(not name.startswith("local/") for name in files))

    def test_installer_does_not_emit_an_update(self):
        compiler = self.root / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        compiler.parent.mkdir(parents=True)
        compiler.touch()
        with patch.dict(os.environ, {"WINDIR": str(self.root)}):
            build_light.build(self.root / "only", 5, "", "", target="installer", check_only=False)
        self.installer.assert_called_once()
        self.platform.assert_called_once()
        self.update.assert_not_called()

    def test_linux_check_does_not_fetch_python_or_create_an_output(self):
        record = json.loads((ROOT / "tools/linux/wheels.json").read_bytes())["python"]
        cached = self.root / "python.tar.gz"
        for field in ({"digest": "missing"}, {"size": True}, {"name": "../outside"}, {"browser_download_url": ""}):
            with self.assertRaises(ValueError):
                build_linux.archive_location(cached, {**record, **field})
        contents = b"simulated archive"
        record.update(digest="sha256:" + hashlib.sha256(contents).hexdigest(), size=len(contents))
        files = {"tools/linux/wheels.json": json.dumps({"python": record}).encode()}
        with (patch.object(build_linux, "collect", return_value={}),
              patch.object(build_linux, "application", return_value=files),
              patch.object(build_linux, "canvas", return_value=({}, "0.3.7")),
              patch.object(build_linux, "archive_location", return_value=cached),
              patch.object(build_linux, "python_archive", side_effect=AssertionError("network"))):
            self.assertIn("download required", build_linux.plan(check_only=True)["python"])
            self.assertEqual(list(self.root.iterdir()), [])
            cached.write_bytes(contents)
            self.assertEqual(build_linux.plan(cached, check_only=True)["python"], "verified")
            cached.write_bytes(contents[::-1])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                build_linux.plan(cached, check_only=True)

    def test_linux_refuses_existing_destinations_before_opening_any_inputs(self):
        dest = self.root / build_linux.INSTALLER
        dest.write_text("existing")
        with patch.object(build_linux, "plan", side_effect=AssertionError("destination must be checked first")), \
                self.assertRaisesRegex(ValueError, "已存在"):
            build_linux.build(self.root)
        self.assertEqual(dest.read_text(), "existing")
