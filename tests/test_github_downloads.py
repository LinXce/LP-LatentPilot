"""Release responses and download contents are fixtures. Never hit GitHub from a test."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from lp_trainer.files import UserError
from provision import github


class Body(io.BytesIO):
    status = 200


class GitHub(unittest.TestCase):
    content = b"fixture"
    digest = hashlib.sha256(content).hexdigest()
    row = dict(name="LP-LatentPilot-Install.exe", size=len(content), state="uploaded", id=12,
               digest="sha256:" + digest, browser_download_url="https://example.invalid/not-used")
    zip = dict(row, name="LP-LatentPilot-0.6.58-r3-Update.zip")
    linux = dict(row, name="LP-LatentPilot-0.6.58-linux-x86_64.run")

    def latest(self, mode, *rows, **fields):
        data = {"draft": False, "prerelease": False, "assets": rows, **fields}
        with patch.object(github, "_open", return_value=Body(json.dumps(data).encode())):
            return github.latest(mode)

    def test_select_exact_asset_and_ignore_user_supplied_url(self):
        for mode, expected in (("windows", self.row), ("linux", self.linux), ("update", self.zip)):
            result = self.latest(mode, self.zip, self.row, self.linux)
            self.assertEqual((result.name, result.digest), (expected["name"], self.digest))
            with patch("urllib.request.build_opener") as opener:
                github._open(result)
                req = opener.return_value.open.call_args.args[0]
                self.assertEqual(req.full_url, github.API + "/assets/12")
                self.assertEqual(req.get_header("Accept"), "application/octet-stream")
        self.assertIsNone(self.latest("update", self.row, dict(self.row, name="Source code.zip")))
        self.assertIsNone(self.latest("windows", dict(self.row, name="../LP-LatentPilot-Install.exe")))

    def test_404_is_no_release_other_errors_are_not_current(self):
        for code in (404, 403, 500):
            with patch.object(github, "_open", side_effect=HTTPError("test", code, "", {}, None)):
                if code == 404:
                    self.assertIsNone(github.latest("update"))
                else:
                    with self.assertRaises(UserError):
                        github.latest("update")

    def test_reject_ambiguous_draft_oversize_or_unverifiable_downloads(self):
        for bad in ({"id": True}, {"size": 0}, {"size": (64 << 20) + 1},
                    {"digest": None}, {"digest": "sha1:" + self.digest}):
            with self.subTest(row=bad), self.assertRaises(UserError):
                self.latest("update", {**self.zip, **bad})
        with self.assertRaises(UserError):
            self.latest("update", self.zip, self.zip)
        with self.assertRaises(UserError):
            self.latest("linux", self.linux, prerelease=True)
        with self.assertRaises(UserError):
            self.latest("windows", self.row, draft=True)

    def test_download_is_atomic_verified_and_never_overwrites_existing_file(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        asset = self.latest("windows", self.row)
        for bad in (self.content[:-1], b"changed", self.content + b"x"):
            with patch.object(github, "_open", return_value=Body(bad)), self.assertRaises(UserError):
                github.download(asset, folder)
            self.assertEqual(list(folder.iterdir()), [])
        with patch.object(github, "_open", return_value=Body(self.content)) as opener:
            path = github.download(asset, folder)
            self.assertEqual(github.download(asset, folder), path)
            self.assertEqual(path.read_bytes(), self.content)
            path.write_bytes(b"mine")
            with self.assertRaises(UserError):
                github.download(asset, folder)
            self.assertEqual(path.read_bytes(), b"mine")
            opener.assert_called_once()

    def test_redirect_accepts_only_the_release_cdn(self):
        redirect = github._Redirect()
        request = Request(github.API + "/assets/42")
        for url in ("http://release-assets.githubusercontent.com/asset",
                    "https://release-assets.githubusercontent.com.example.com/a", "file:///local",
                    "https://user@objects.githubusercontent.com/asset"):
            with self.assertRaises(UserError):
                redirect.redirect_request(request, None, 302, "", {}, url)
        valid = "https://release-assets.githubusercontent.com/file?test=1"
        self.assertEqual(redirect.redirect_request(request, None, 302, "", {}, valid).full_url, valid)
