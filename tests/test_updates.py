"""Exercise offline application changes with tiny archives and isolated installations."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "LP-Trainer/src")]

from provision import deploy, github, install, release, switch, update_zip, updates  # noqa: E402

from lp_trainer.files import UserError, exclusive_lock, fingerprint, sha256, write_json  # noqa: E402
from lp_trainer.pins import LOCKS, pins  # noqa: E402


class Updates(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        for module in (deploy, updates):
            self.enterContext(patch.object(module, "platform_check"))
        self.source = self.work / "kit"
        self.app = self.work / "训练 & 测试"
        self.files = {
            "LP-LatentPilot.exe": b"MZ-test", "tools/setup.py": b"pass",
            **{name: b"fixture" for name in release._UPDATER},
            "LP-Trainer/pyproject.toml": b"# test", "LP-Canvas/dist/index.html": b"v1",
            "LP-Canvas/dist/monitor.html": b"v1", "LP-Canvas/dist/assets/index-old.js": b"old",
            **{f"LP-Trainer/requirements-{name}.txt":
               (ROOT / f"LP-Trainer/requirements-{name}.txt").read_bytes() for name in LOCKS},
        }
        self.kit = {release.KIT + "python/python.exe": b"MZ-python", release.KIT + "kit.json": b"{}"}
        self.new = {**self.files, "LP-Canvas/dist/index.html": b"v2", "LP-Canvas/dist/assets/index-new.js": b"new",
                    "tools/provision/new.py": b"# new file", "LP-LatentPilot.exe": b"MZ-new"}
        del self.new["LP-Canvas/dist/assets/index-old.js"]
        self.base = {"product": release.PRODUCT, "trainer": "0.5.0", "canvas": "0.3.0", "revision": 1,
                     "lock": fingerprint(pins(ROOT / "LP-Trainer")), "offline": False}
        for name, data in {**self.files, **self.kit}.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        write_json(self.source / "suite.json", self.meta({**self.files, **self.kit}, 1))
        self.app.mkdir()
        deploy.fresh(self.source, self.app, self.notice)
        self.local = self.app / "local"
        self.package = self.work / "更新.zip"
        self.archive(self.new)

    @staticmethod
    def notice(_):
        pass

    def meta(self, table, revision):
        return {**self.base, "revision": revision,
                "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in table.items()}}

    def archive(self, table, revision=2, lock=None, **fields):
        with zipfile.ZipFile(self.package, "w") as out:
            meta = {**self.meta(table, revision), **fields}
            if lock:
                meta["lock"] = lock
            out.writestr("suite.json", json.dumps(meta))
            for name, data in table.items():
                out.writestr(name, data)

    def stage(self):
        offer = updates.run(self.app, "local", selected=self.package)
        self.assertEqual(offer["state"], "available")
        self.assertEqual(updates.run(self.app, "stage", token=offer["token"])["state"], "ready")
        return offer["token"]

    def assert_previous(self):
        self.assertEqual(release.read(self.app)["revision"], 1)
        release.verify(self.app, release.read(self.app))
        self.assertFalse((self.app / "tools/provision/new.py").exists())
        self.assertFalse((self.app / switch.PENDING).exists())

    def test_bilingual_release_notes_survive_status_stage_and_whitespace(self):
        notes = {"notes": "新版", "notes_en": "Changes {0} 中文"}
        self.archive(self.new, notes=" 新版 ", notes_en="Changes {0} 中文\n")
        offer = updates.run(self.app, "local", selected=self.package)
        ready = updates.run(self.app, "stage", token=offer["token"])
        for item in (offer, ready, updates.run(self.app, "status")):
            self.assertEqual(update_zip.notes(item), notes)
        self.assert_previous()

    def test_invalid_notes_or_unlisted_file_rejected_before_staging(self):
        for fields in ({"notes": "x" * 1201}, {"notes_en": None}, {"notes_en": "x" * 1201}):
            self.archive(self.new, **fields)
            with self.assertRaisesRegex(UserError, "更新说明"):
                update_zip.index(self.package)
        self.archive(self.new)
        with zipfile.ZipFile(self.package, "a") as package:
            package.writestr("unlisted.txt", "not application data")
        with self.assertRaisesRegex(UserError, "清单"):
            update_zip.index(self.package)
        self.assert_previous()

    def github_asset(self, **fields):
        return github.Asset(**{"name": "LP-LatentPilot-0.5.0-r2-Update.zip", "number": 42,
                              "size": self.package.stat().st_size, "digest": sha256(self.package),
                              "version": "0.5.0", "revision": 2, **fields})

    def test_github_is_opt_in_rechecks_download_then_uses_same_local_staging(self):
        asset = self.github_asset()
        body = io.BytesIO(self.package.read_bytes())
        body.status = 200
        with patch.object(github, "latest", return_value=asset) as fetch, \
                patch.object(github, "_open", return_value=body) as get:
            updates.run(self.app, "status")
            fetch.assert_not_called()
            meta = updates.run(self.app, "github")
            self.assertEqual((meta["state"], meta["token"]), ("online", asset.digest))
            get.assert_not_called()
            messages = []
            result = updates.run(self.app, "download", token=meta["token"], notify=messages.append)
            self.assertEqual(result["state"], "ready")
            self.assertTrue(any("100%" in message for message in messages))
            self.assertEqual(updates.run(self.app, "status")["state"], "ready")
            self.assertEqual(fetch.call_count, 2)
            get.assert_called_once_with(asset)
            self.assert_previous()
        with patch.object(github, "_open", side_effect=AssertionError("unexpected network")):
            token = asset.digest
            self.assertEqual(updates.run(self.app, "verify", token=token)["state"], "verified")
            self.assert_previous()
            self.assertEqual(updates.run(self.app, "apply", token=token)["revision"], 2)
        self.assertFalse((self.local / "updates" / (token + ".zip")).exists())

    def test_online_dependency_change_requires_consent_before_downloading_environment(self):
        file = "LP-Trainer/requirements-service-win-cu130.txt"
        lock = fingerprint({**pins(self.app / "LP-Trainer"), "extra": "1.0"})
        self.archive({**self.new, file: self.new[file] + b"\nextra==1.0\n"}, lock=lock)
        asset = self.github_asset()
        body = io.BytesIO(self.package.read_bytes())
        body.status = 200
        with patch.object(github, "latest", return_value=asset), patch.object(github, "_open", return_value=body), \
                patch.object(install, "install") as build:
            result = updates.run(self.app, "download", token=asset.digest)
            self.assertEqual(result["state"], "available")
            self.assertTrue(result["dependencies"])
            build.assert_not_called()
        self.assertFalse((self.local / "updates/ready.json").exists())
        self.assert_previous()

    def test_online_update_stops_on_modified_application_and_keeps_file(self):
        asset = self.github_asset()
        path = self.app / "tools/app_update.py"
        path.write_bytes(b"user modifications")
        body = io.BytesIO(self.package.read_bytes())
        body.status = 200
        with patch.object(github, "latest", return_value=asset), patch.object(github, "_open", return_value=body), \
                self.assertRaisesRegex(UserError, "本地改动"):
            updates.run(self.app, "download", token=asset.digest)
        self.assertEqual(path.read_bytes(), b"user modifications")
        self.assertFalse((self.local / "updates/ready.json").exists())

    def test_changed_release_and_source_workspace_cannot_download(self):
        with patch.object(github, "latest", return_value=self.github_asset()) as get:
            with self.assertRaisesRegex(UserError, "源码"):
                updates.run(self.work, "github")
            get.assert_not_called()
            with self.assertRaisesRegex(UserError, "已变化"):
                updates.run(self.app, "download", token="0" * 64)
        with patch.object(github, "latest", return_value=None):
            self.assertEqual(updates.run(self.app, "github")["state"], "idle")
        self.assert_previous()

    def test_github_zip_revision_must_match_name_and_cannot_replace_edited_cache(self):
        asset = self.github_asset(revision=3)
        with patch.object(github, "latest", return_value=asset), patch.object(
                github, "download", return_value=self.package), self.assertRaisesRegex(UserError, "不匹配"):
            updates.run(self.app, "download", token=asset.digest)
        self.assertFalse((self.local / "updates/offer.json").exists())
        token = updates.run(self.app, "local", selected=self.package)["token"]
        cached = self.local / "updates" / (token + ".zip")
        cached.write_bytes(b"mine")
        with self.assertRaisesRegex(UserError, "未覆盖"):
            updates.run(self.app, "stage", token=token)
        self.assertEqual(cached.read_bytes(), b"mine")
        self.assert_previous()

    def test_local_apply_has_no_network_and_keeps_workspace_and_unknown_files(self):
        paths = ["user/settings.json", "output/result.safetensors", "workflows/a.lpflow.json", "cache/a",
                 "local/mine.txt", "LP-Trainer/user.py"]
        for name in paths:
            dest = self.app / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(b"keep")
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError("network")):
            token = self.stage()
            self.package.unlink()
            self.assertEqual(updates.run(self.app, "status")["state"], "ready")
            self.assertEqual(updates.run(self.app, "verify", token=token)["state"], "verified")
            self.assert_previous()
            result = updates.run(self.app, "apply", token=token)
        self.assertEqual(result["state"], "installed")
        self.assertEqual(result["changed"], 6)
        self.assertEqual(release.read(self.app)["revision"], 2)
        self.assertEqual((self.local / result["backup"] / release.LAUNCHER).read_bytes(), b"MZ-test")
        self.assertFalse((self.app / "LP-Canvas/dist/assets/index-old.js").exists())
        self.assertEqual(updates.run(self.app, "status")["state"], "idle")
        release.verify(self.app, release.read(self.app))
        for name in paths:
            self.assertEqual((self.app / name).read_bytes(), b"keep")

    def test_legacy_zip_v0_and_unsupported_targets(self):
        old = release.read(self.app)
        del old["revision"], old["lock"]
        write_json(self.app / "suite.json", old)
        self.assertEqual(deploy.inspect(self.app)["revision"], 0)
        deploy.from_installer(self.source, self.app, self.notice)
        self.assert_previous()
        other = self.work / "project"
        other.mkdir()
        (other / "README.md").write_bytes(b"mine")
        for path in (self.work, other, Path("."), Path(self.work.anchor)):
            with self.subTest(path=path), self.assertRaises(UserError):
                deploy.from_installer(self.source, path, self.notice)
        self.assertEqual(updates.run(other, "status"), {"state": "source"})
        (self.app / "LP-Canvas/src").mkdir()
        with self.assertRaises(UserError):
            deploy.inspect(self.app)
        self.assertEqual((other / "README.md").read_bytes(), b"mine")

    def test_active_service_and_nondefault_workers_block_writes(self):
        token = self.stage()
        for file in ("user/service.lock", "user/launcher.lock", "local/runtime-users/work.lock", "local/setup.lock"):
            lock = self.app / file
            lock.parent.mkdir(parents=True, exist_ok=True)
            with exclusive_lock(lock), self.assertRaises(UserError):
                updates.run(self.app, "apply", token=token)
            self.assert_previous()

    def test_installer_recovers_missing_bootstrap_but_does_not_replace_user_files(self):
        kit = self.app / release.KIT
        kit.rename(self.work / "retired")
        self.assertTrue(deploy.from_installer(self.source, self.app, self.notice)["current"])
        self.assert_previous()
        mark = kit / "mine"
        mark.write_bytes(b"keep")
        self.assertTrue(deploy.from_installer(self.source, self.app, self.notice)["current"])
        self.assertEqual(mark.read_bytes(), b"keep")

    def test_reject_wrong_scope_version_and_changes_after_review(self):
        self.archive({key: data for key, data in self.new.items() if key != "tools/app_update.py"})
        with self.assertRaises(UserError):
            updates.run(self.app, "local", selected=self.package)
        for name in ("local/runtime/evil.py", "local/installer/kit.json", "output/a", "user/a.json",
                     "tools/provision/../bad.py", "LP-Canvas/dist/assets/../../user/a.js", "C:/outside"):
            self.archive({**self.new, name: b"bad"})
            with self.subTest(name=name), self.assertRaises(UserError):
                update_zip.index(self.package)
        self.archive(self.new, 0)
        with self.assertRaisesRegex(UserError, "降级"):
            updates.run(self.app, "local", selected=self.package)
        self.archive(self.files, 1)
        self.assertEqual(updates.run(self.app, "local", selected=self.package)["state"], "current")
        self.archive(self.new)
        offer = updates.run(self.app, "local", selected=self.package)
        self.archive(self.new, 3)
        with self.assertRaisesRegex(UserError, "变化"):
            updates.run(self.app, "stage", token=offer["token"])
        self.assert_previous()

    def test_bad_staged_bytes_local_edits_and_collisions_are_preserved(self):
        token = self.stage()
        for action in ("verify", "apply"):
            with self.assertRaises(UserError):
                updates.run(self.app, action, token="d"*64)
        file = self.app / "LP-Canvas/dist/index.html"
        file.write_bytes(b"my changes")
        with self.assertRaisesRegex(UserError, "改动"):
            updates.run(self.app, "apply", token=token)
        self.assertEqual(file.read_bytes(), b"my changes")
        file.write_bytes(b"v1")
        collision = self.app / "LP-Canvas/dist/assets/index-new.js"
        collision.write_bytes(b"my asset")
        with self.assertRaisesRegex(UserError, "未受管理"):
            updates.run(self.app, "verify", token=token)
        with self.assertRaisesRegex(UserError, "未受管理"):
            updates.run(self.app, "apply", token=token)
        self.assertEqual(collision.read_bytes(), b"my asset")
        (self.local / "updates" / (token + ".zip")).write_bytes(b"tampered")
        with self.assertRaisesRegex(UserError, "校验"):
            updates.run(self.app, "verify", token=token)
        self.assert_previous()

    def test_failure_during_activation_reverts_and_retry_works(self):
        token = self.stage()
        with patch.object(deploy, "_validate", side_effect=UserError("probe failed")), self.assertRaises(UserError):
            updates.run(self.app, "apply", token=token)
        self.assert_previous()
        self.assertEqual(updates.run(self.app, "apply", token=token)["state"], "installed")

    def test_changed_dependency_lock_builds_once_and_keeps_old_runtime_until_commit(self):
        file = "LP-Trainer/requirements-service-win-cu130.txt"
        table = {**self.new, file: self.new[file] + b"\nextra==1.0\n"}
        new_lock = fingerprint({**pins(self.app / "LP-Trainer"), "extra": "1.0"})
        self.archive(table, lock=new_lock)
        kit = self.local / "installer/kit.json"
        write_json(kit, {"format": 1, "target": "cp312-win-amd64", "python": {}, "lock": self.base["lock"]})
        current = release.read(self.app)
        current["sha256"][release.KIT + "kit.json"] = sha256(kit)
        write_json(self.app / "suite.json", current)

        def runtime(project, lock):
            directory = project / "local/runtime"
            directory.mkdir(parents=True)
            write_json(directory / "lp-runtime.json", {
                "format": 1, "product": release.PRODUCT, "engine": "0.5.0", "lock": lock})
            return directory

        original = runtime(self.app, self.base["lock"])
        with patch.object(install, "install", side_effect=lambda app, *a, **kw: runtime(app, new_lock)) as build:
            offer = updates.run(self.app, "local", selected=self.package)
            self.assertTrue(offer["dependencies"])
            build.assert_not_called()
            token = self.stage()
            self.stage()
            build.assert_called_once()
        self.assertEqual(install.managed(original)["lock"], self.base["lock"])
        collision = self.app / "LP-Canvas/dist/assets/index-new.js"
        collision.write_bytes(b"mine")
        with patch.object(install, "verify_runtime"), patch.object(deploy, "_validate"):
            with self.assertRaisesRegex(UserError, "未受管理"):
                updates.run(self.app, "apply", token=token)
            self.assertEqual(updates.run(self.app, "status")["state"], "ready")
            collision.unlink()
            result = updates.run(self.app, "apply", token=token)
        self.assertFalse(result["reused"])
        self.assertEqual(install.managed(original)["lock"], new_lock)
        self.assertEqual(install.managed(self.local / result["backup"] / "local/runtime")["lock"], self.base["lock"])
        self.assertEqual(json.loads(kit.read_bytes())["lock"], new_lock)
        release.verify(self.app, release.read(self.app))

    def test_interruption_recoverable_after_process_restart(self):
        token = self.stage()
        with patch.object(deploy, "_validate", side_effect=KeyboardInterrupt), \
                patch.object(switch, "recover", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            updates.run(self.app, "apply", token=token)
        with self.assertRaisesRegex(UserError, "恢复"):
            deploy.inspect(self.app)
        self.assertTrue(deploy.restore(self.app))
        self.assert_previous()

    def test_recovery_record_copied_to_source_checkout_cannot_restore_files(self):
        pending = self.app / switch.PENDING
        write_json(pending, {"backup": "update-backup-" + "f" * 12})
        marker = self.app / "tools/source.py"
        marker.write_bytes(b"mine")
        with patch.object(switch, "recover") as recover, self.assertRaisesRegex(UserError, "不会覆盖源码"):
            deploy.restore(self.app)
        recover.assert_not_called()
        self.assertEqual(marker.read_bytes(), b"mine")
        self.assertTrue(pending.exists())

    def test_malicious_recovery_record_cannot_target_workspace(self):
        backup = self.local / ("update-backup-" + "1"*12)
        backup.mkdir()
        path = self.app / "private"
        path.write_bytes(b"me")
        write_json(self.app / switch.PENDING, {"backup": backup.name, "files": {
            "suite.json": [None, sha256(self.app / "suite.json")], "private": [None, sha256(path)]}, "groups": []})
        with install.maintenance(self.app), self.assertRaises(UserError):
            switch.recover(self.app)
        self.assertEqual(path.read_bytes(), b"me")
        self.assertTrue((self.app / "suite.json").is_file())
