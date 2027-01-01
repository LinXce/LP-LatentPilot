"""Reopening a Canvas must never start a second server or trust a port alone."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_service import launcher
from lp_service.instance import FILENAME, advertise, descriptor
from lp_trainer.files import UserError, exclusive_lock


class LauncherTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        base = Path(work.name).resolve()
        self.canvas = base / "画布 dist"
        self.canvas.mkdir()
        (self.canvas / "index.html").touch()
        self.home = base / "本机服务"
        self.home.mkdir()
        self.args = launcher.arguments([str(self.canvas), "--home", str(self.home)])
        self.app = SimpleNamespace(state=SimpleNamespace(roots=SimpleNamespace(allow_picker=False)))

    def live(self):
        return advertise(self.app, self.home, self.args.port, self.canvas)

    def test_desktop_handoff_and_service_only_output(self):
        url = "http://127.0.0.1:7357/"
        instance = "1a" * 24
        with patch.object(launcher, "ensure", return_value=(url, True, instance)):
            self.assertIn("已连接", launcher.launch(self.args))
            self.args.desktop = True
            data = json.loads(launcher.launch(self.args))
            self.assertEqual(
                data,
                {
                    "desktop": 1,
                    "port": 7357,
                    "instance": instance,
                    "monitor": False,
                    "gpu_ui": False,
                    "no_picker": False,
                    "profile": str(self.home / "desktop-webview"),
                },
            )
            self.args.monitor = True
            self.assertTrue(json.loads(launcher.launch(self.args))["monitor"])
            self.args.gpu_ui = True
            self.args.no_picker = True
            self.assertTrue(json.loads(launcher.launch(self.args))["no_picker"])
            self.assertTrue(json.loads(launcher.launch(self.args))["gpu_ui"])
            self.args.no_open = True
            self.assertTrue(launcher.launch(self.args).endswith("/monitor.html"))
            self.assertFalse((self.home / "desktop-webview").exists())

    def test_unknown_file_preserved_even_on_exit(self):
        name = self.home / FILENAME
        with self.live():
            self.assertEqual(descriptor(self.home)["instance"], self.app.state.instance)
            name.write_text("personal file", encoding="utf8")
        with self.assertRaisesRegex(UserError, "已保留"), self.live():
            self.fail("must not replace an unrelated file")
        self.assertEqual(name.read_text(encoding="utf8"), "personal file")

    def test_installer_default_language_is_optional_and_scoped_to_the_bundled_canvas(self):
        root = self.canvas.parent
        (root / "LP-Trainer").mkdir()
        (root / "LP-Trainer/pyproject.toml").touch()
        (root / "local").mkdir()
        (root / "local/setup-language.json").write_text('{"locale":"en"}', encoding="utf8")
        self.args.desktop = True
        with patch.object(launcher, "ensure", return_value=("http://127.0.0.1:7357/", True, "1a" * 24)):
            self.assertNotIn("english", json.loads(launcher.launch(self.args)))
            self.args.canvas = root / "LP-Canvas/dist"
            self.args.canvas.mkdir(parents=True)
            (self.args.canvas / "index.html").touch()
            self.assertTrue(json.loads(launcher.launch(self.args))["english"])

    def test_request_requires_current_lock_home_port_environment_and_session(self):
        args = self.args
        with self.live(), patch("http.client.HTTPConnection") as http:
            self.assertFalse(launcher.ready(args))
            with exclusive_lock(self.home / "service.lock"):
                self.assertFalse(launcher.ready(args, previous=descriptor(self.home)))
                with patch.object(args, "port", 52000), self.assertRaisesRegex(UserError, "其他端口"):
                    launcher.ready(args)
                with patch.object(args, "canvas", self.canvas.parent), self.assertRaises(UserError):
                    launcher.ready(args)
                with patch("sys.executable", "other"), self.assertRaises(UserError):
                    launcher.ready(args)
                http.assert_not_called()
                reply = http.return_value.getresponse.return_value
                reply.status = 200
                reply.headers.get_content_type.return_value = "application/json"
                session = {"api": 1, "token": "for-test", "instance": self.app.state.instance}
                reply.read.return_value = json.dumps(session).encode()
                with patch.object(launcher, "spawn") as spawn:
                    self.assertEqual(
                        launcher.ensure(args), ("http://127.0.0.1:7357/", True, self.app.state.instance)
                    )
                    spawn.assert_not_called()
                http.return_value.request.assert_called_once_with(
                    "GET", "/api/v1/session", headers={"X-LP-Canvas": "1"}
                )
                for body in (
                    b"{}",
                    b"not-json",
                    json.dumps({**session, "instance": "different"}).encode(),
                    json.dumps({**session, "closing": True}).encode(),
                ):
                    reply.read.return_value = body
                    with self.subTest(body=body), self.assertRaises(UserError):
                        launcher.ready(args)
                reply.status = 302
                with self.assertRaises(UserError):
                    launcher.ready(args)
        self.assertIsNone(descriptor(self.home))

    def test_flags_cannot_silently_change_picker_or_start_missing_assets(self):
        self.app.state.roots.allow_picker = True
        self.args.no_picker = True
        with (
            self.live(),
            exclusive_lock(self.home / "service.lock"),
            self.assertRaisesRegex(UserError, "picker"),
        ):
            launcher.ready(self.args)
        with patch.object(launcher, "spawn") as spawn:
            self.args.monitor = True
            with self.assertRaisesRegex(UserError, "轻量监视"):
                launcher.ensure(self.args)
            (self.canvas / "index.html").unlink()
            with self.assertRaisesRegex(UserError, "构建"):
                launcher.ensure(self.args)
            spawn.assert_not_called()

    def test_arguments_reject_accidental_cwd_root_and_invalid_port(self):
        for path in ("", ".", self.home.anchor):
            with self.subTest(path=path), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                launcher.arguments([str(self.canvas), "--home", path])
        for port in ("-1", "0", "65536"):
            with self.subTest(port=port), self.assertRaisesRegex(UserError, "端口"):
                launcher.arguments([str(self.canvas), "--port", port])
