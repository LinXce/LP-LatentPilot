"""Windows picker ownership without opening windows on the user's desktop."""

import ctypes as ct
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from lp_service import picker, winfolders
from lp_service.errors import Problem
from lp_service.resources import Roots


class FolderFocus(unittest.TestCase):
    instance = "aa" * 24

    def setUp(self):
        self.native = Mock()
        self.native.GetForegroundWindow.return_value = 0x123456
        self.native.IsIconic.return_value = False
        self.native.IsWindowEnabled.return_value = True
        self.window = "LPLatentPilot." + self.instance

        def classname(hwnd, name, count):
            self.assertEqual(hwnd.value, 0x123456)
            name.value = self.window
            return len(self.window)

        self.native.GetClassNameW.side_effect = classname
        self.enterContext(patch.object(ct, "WinDLL", return_value=self.native, create=True))

    def test_owner_requires_active_matching_editor(self):
        self.assertEqual(winfolders.foreground_owner(self.instance), 0x123456)
        self.assertIsNone(winfolders.foreground_owner("bb" * 24))
        self.native.IsIconic.return_value = True
        self.assertIsNone(winfolders.foreground_owner(self.instance))
        self.native.IsIconic.return_value = False
        self.native.IsWindowEnabled.return_value = False
        self.assertIsNone(winfolders.foreground_owner(self.instance))
        self.native.GetForegroundWindow.return_value = None
        self.assertIsNone(winfolders.foreground_owner(self.instance))
        self.native.EnableWindow.assert_not_called()

    def test_native_picker_preserves_single_multi_and_cancel_results(self):
        for role, paths in (("data", ["图 A"]), ("workflows", []), ("models_many", ["a", "b"]),
                            ("models_many", [])):
            buf = io.StringIO()
            with (self.subTest(role=role, paths=paths), redirect_stdout(buf), patch.object(sys, "platform", "win32"),
                  patch.object(sys, "argv", ["picker", role, self.instance]),
                  patch.object(winfolders, "choose", return_value=paths) as choose):
                picker.main()
                self.assertEqual(choose.call_args.args, (0x123456,))
                if role == "models_many":
                    self.assertEqual(json.loads(buf.getvalue()), paths)
                else:
                    self.assertFalse(choose.call_args.kwargs["multiple"])
                    self.assertEqual(buf.getvalue().strip(), paths[0] if paths else "")

    def test_picker_timeout_recovers_only_its_own_disabled_window(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        auth = Roots(root, picker=True)
        auth.desktop_instance = self.instance
        for changed in (False, True):
            self.native.IsWindowEnabled.return_value = True
            self.native.EnableWindow.reset_mock()

            def timeout(args, changed=changed, **kwargs):
                self.assertEqual(args[-2:], ["data", self.instance])
                self.native.IsWindowEnabled.return_value = False
                if changed:
                    self.window = "Another window"
                raise subprocess.TimeoutExpired(args, 180)

            with (patch.object(sys, "platform", "win32"), patch.object(subprocess, "run", side_effect=timeout),
                  self.assertRaisesRegex(Problem, "超时")):
                auth.choose("data")
            self.assertFalse(auth.picking.locked())
            if changed:
                self.native.EnableWindow.assert_not_called()
            else:
                self.native.EnableWindow.assert_called_once()
                hwnd, enabled = self.native.EnableWindow.call_args.args
                self.assertEqual((hwnd.value, enabled), (0x123456, True))
