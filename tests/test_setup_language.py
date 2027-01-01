"""Language, offline metadata and UI state. No download, install or model is required."""

import ast
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

import app_update
import setup
from lp_service.paths import canvas_english, installation_language
from provision import language, online
from provision.english import ENGLISH


class Language(unittest.TestCase):
    def setUp(self):
        self.addCleanup(language.select, language.current)
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.project = self.work / "安装目录 {0} $&"
        (self.project / "LP-Canvas/dist").mkdir(parents=True)
        (self.project / "LP-Trainer").mkdir()
        (self.project / "LP-Trainer/pyproject.toml").touch()

    def test_english_setup_covers_program_strings_and_preserves_arguments(self):
        slots = lambda s: sorted(re.findall(r"\{\d+\}", s))
        source = ROOT / "tools/provision/english.py"
        tree = ast.parse(source.read_bytes())
        self.assertEqual(len(ENGLISH), len(tree.body[-1].value.keys))
        for key, value in ENGLISH.items():
            self.assertTrue(value.strip(), key)
            self.assertEqual(slots(key), slots(value), key)
            if key != "English":
                self.assertNotRegex(value, r"[\u3400-\u9fff]", key)
        tools = ROOT / "tools"
        files = [tools / "setup.py", tools / "app_update.py", *tools.glob("linux/*.py"),
                 *(p for p in tools.glob("provision/*.py") if p.name not in ("language.py", "english.py"))]
        for path in files:
            body = ast.parse(path.read_bytes())
            for node in ast.walk(body):
                if isinstance(node, ast.JoinedStr):
                    fields = iter(range(256))
                    text = "".join(v.value if isinstance(v, ast.Constant) else "{%d}" % next(fields)
                                   for v in node.values)
                    for v in node.values:
                        v.fragment = True
                elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                      and not getattr(node, "fragment", False)):
                    text = node.value
                else:
                    continue
                if (re.search(r"[\u3400-\u9fff]", text) and not text.endswith(".md")
                        and not text.startswith("[Desktop Entry]")):
                    self.assertIn(text, ENGLISH, f"{path.name} line {node.lineno}")

    def test_default_is_only_used_for_bundled_entries_and_invalid_files_are_ignored(self):
        canvas = self.project / "LP-Canvas/dist"
        self.assertFalse(canvas_english(canvas))
        language.select("en")
        language.remember(self.project)
        self.assertTrue(canvas_english(canvas))
        self.assertFalse(canvas_english(self.project / "LP-Canvas/custom"))
        self.assertEqual(language.default(self.project), "en")
        self.assertFalse((self.project / "user").exists())
        pref = self.project / "local/setup-language.json"
        for data in ('{"locale":"en","extra":true}', '{"locale":"other"}', '[]', 'en', 'x' * 1280):
            pref.write_text(data)
            self.assertIsNone(installation_language(self.project))
            language.remember(self.project)
            self.assertEqual(pref.read_text(), data)

    def test_setup_cli_has_explicit_network_consent_and_locale(self):
        language.select("zh-CN")
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as result:
            setup.arguments(["--lang", "en", "--help"])
        self.assertEqual(result.exception.code, 0)
        self.assertIn("Check the runtime", out.getvalue())
        self.assertIn("--official", out.getvalue())
        with (patch.object(setup, "ROOT", self.project), patch.object(setup, "install", return_value={}) as install,
              patch("sys.stderr", new=io.StringIO()), patch("builtins.print")):
            for args in (["--official"], ["--install", "--source", "offline", "--official"]):
                with self.assertRaises(SystemExit):
                    setup.main(args)
            install.assert_not_called()
            setup.main(["--install", "--source", "online", "--lang", "en", "--official"])
            self.assertFalse(install.call_args.kwargs["use_mirrors"])
            self.assertFalse((self.project / "local").exists())

    def test_progress_and_diagnostics_are_localized_without_touching_values(self):
        language.select("en")
        name = "本地缓存 {0} $&"
        error = "程序文件有本地改动，已停止更新 " + name
        self.assertEqual(language.show(language.diagnostic(error)), "Update stopped. Local changes found in " + name)
        self.assertEqual(language.show(language.diagnostic("F:/模型/安装目录")), "F:/模型/安装目录")
        reason = "独立环境仍在使用，暂不能安装或修复。请先正常退出训练与服务。"
        nested = language.Text("{0}", language.diagnostic(ValueError(reason)))
        self.assertEqual(language.show(nested), ENGLISH[reason])
        self.assertEqual(language.show(language.diagnostic("abc 12 不满足 >=13")), "abc 12 does not meet the requirement >=13")
        msg = online.DownloadProgress("下载与校验 {0}/{1}  ·  {2}  ·  {3}   {4} / {5} MiB   {6}%",
                                      2, 4, "torch", language.Text("清华镜像"), 10, 40, 25)
        stream = io.StringIO()
        with redirect_stdout(stream):
            app_update.send({"state": "progress", "message": msg})
        event = json.loads(stream.getvalue())
        self.assertIn("Tsinghua mirror", event["message_en"])
        self.assertIn("清华镜像", event["message"])
        self.assertTrue(event["message_en"].endswith("25%"))


@unittest.skipUnless(sys.platform == "win32", "Windows setup window")
class SetupUI(unittest.TestCase):
    def setUp(self):
        import tkinter as tk

        self.addCleanup(language.select, language.current)
        language.select("zh-CN")
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.project = self.work / "安装目录 {0} $&"
        self.project.mkdir()
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.addCleanup(self.root.update_idletasks)
        self.errors = []
        self.enterContext(patch("provision.window.Window._callback_error",
                                lambda self_, kind, exc, tb: self.errors.append((kind, str(exc)))))

    def texts(self):
        pending = [self.root]
        texts = []
        while pending:
            item = pending.pop()
            pending.extend(item.winfo_children())
            if hasattr(item, "lp_caption"):
                texts.append(str(item["text"]))
        self.assertEqual(self.errors, [])
        return "\n".join(texts)

    def test_destination_keeps_the_typed_path_and_review(self):
        from provision import first

        info = {"trainer": "0.6.0", "canvas": "0.4.0", "revision": 5}
        with patch.object(first.release, "read", return_value=info):
            screen = first.Destination(self.root, self.work, self.project)
        self.assertIn("检查目录", self.texts())
        screen.language_button.invoke()
        self.assertIn("Check folder", self.texts())
        self.assertEqual(screen.path.get(), str(self.project))
        screen.review()
        self.assertIn("Install and continue", self.texts())
        self.assertIn(str(self.project), self.texts())
        screen.language_button.invoke()
        self.assertIn("安装并继续", self.texts())
        self.assertFalse(any(self.project.iterdir()))

    def test_wizard_preserves_choices_and_local_files_on_switch(self):
        from provision import wizard

        self.enterContext(patch.object(wizard.Wizard, "check"))
        screen = wizard.Wizard(self.root, self.project)
        self.root.update_idletasks()
        data = {"state": "ready", "gpus": [], "webview": "1", "ram_mib": 12345, "space_gib": 123,
                "environment": {"python": "3.12", "engine_version": "0.5.0", "cuda": {"available": True},
                                "lock": {"count": 3, "differences": [], "managed": True}},
                "download": {"count": 3, "bytes": 2 << 30, "remaining": 123 << 20},
                "storage": "project", "busy": False, "canvas": True, "sources": ["online"]}
        screen.environment(data)
        self.assertEqual(screen.source.get(), "")
        screen.source.set("online")
        screen.official.set(True)
        screen.language_button.invoke()
        self.assertEqual(screen.source.get(), "online")
        self.assertTrue(screen.official.get())
        self.assertIn("123.0 MiB", self.texts())
        self.assertIn("Export report", self.texts())
        self.assertNotRegex(self.texts().replace("简体中文", ""), r"[\u3400-\u9fff]")
        self.root.update_idletasks()
        self.assertLess(screen.bar.winfo_reqwidth(), 764)
        self.assertLess(screen.language_button.master.winfo_reqwidth(), 764)
        screen.storage()
        self.assertIn("Custom storage folder", self.texts())
        screen.directory.set(str(self.project))
        screen.scan_page({"models": [{"id": "moss", "name": "自己起的名字 {0}", "files": 2,
                                      "proof": "fixture", "shared_weights": True},
                                     {"id": "missing", "name": "Krea 2", "missing": 1, "parts": ["text_encoder"]}]})
        tick = screen.choices["moss"][0]
        tick.set(True)
        screen.language_button.invoke()
        self.assertIn("自己起的名字 {0}", self.texts())
        self.assertIn("添加所选底模", self.texts())
        screen.language_button.invoke()
        self.assertIn("Shared weights", self.texts())
        self.assertIn("Missing Text encoder", self.texts())
        self.assertEqual(screen.directory.get(), str(self.project))
        self.assertTrue(tick.get())
        self.assertFalse(any(self.project.iterdir()))

    def test_resume_after_closing_first_setup_uses_the_language_just_selected(self):
        from provision import wizard

        self.enterContext(patch.object(wizard.Wizard, "check"))
        (self.project / "suite.json").touch()
        (self.project / "local").mkdir()
        (self.project / "local/setup-pending").touch()
        screen = wizard.Wizard(self.root, self.project)
        screen.language_button.invoke()
        self.assertEqual(language.default(self.project), "en")
        (self.project / "local/setup-pending").unlink()
        screen.language_button.invoke()
        self.assertEqual(language.current, "zh-CN")
        self.assertEqual(language.default(self.project), "en")
