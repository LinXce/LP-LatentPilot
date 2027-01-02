"""Offline tests for one workspace and two independently versioned packages."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import source_snapshots as snapshots
import suite_checks
from suite_files import ROOT, collect, validate_bytes, validate_path


class TempCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.store = self.base / "版本库"


class SourceTests(TempCase):
    def test_new_snapshots_skip_local_records_and_keep_experiment_code_and_guides(self):
        public = {
            "LP-Canvas/docs/用户节点手册.md", "LP-Trainer/docs/14-安装与迁移.md",
            "LP-Trainer/experiments/demo/README.md", "LP-Trainer/experiments/demo/run.py",
        }
        private = {
            "docs/架构复查-1.2.3.md", "docs/technical-reports/results.json",
            "LP-Canvas/docs/联调与复查.md", "LP-Canvas/docs/参考与性能.md",
            "LP-Canvas/docs/交互性能-1.2.3.json", "LP-Canvas/docs/浏览器实测.json",
            "LP-Trainer/ROADMAP.md", "LP-Trainer/docs/04-验收方案.md",
            "LP-Trainer/experiments/latest.md", "LP-Trainer/experiments/times.json",
        }
        for name in public | private:
            item = self.base / name
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(b"record")
        self.assertEqual(set(collect(self.base)), public)
        for name in private:
            self.assertEqual((self.base / name).read_bytes(), b"record")

    def test_local_data_stays_out_and_model_code_stays_in(self):
        code = "LP-Trainer/src/lp_trainer/models/model.py"
        for name in (
            "local/notes.md",
            "LP-LatentPilot.exe",
            "AGENTS.md",
            "LP-Canvas/.env",
            "LP-Canvas/node_modules/m/a.js",
            "LP-Canvas/dist/index.html",
            "LP-Trainer/local/config.toml",
            "LP-Trainer/runs/out.json",
            "LP-Trainer/models/weights.bin",
            "LP-Trainer/.venv/x.py",
            "LP-Trainer/secrets.json",
            "LP-Canvas/credentials.json",
            "LP-Trainer/run.local.toml",
            "LP-Canvas/logs/output.txt",
            code,
        ):
            p = self.base / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        self.assertEqual(collect(self.base), {code: b"x"})

    def test_unreviewed_directory_is_reported(self):
        (self.base / "unreviewed").mkdir()
        with self.assertRaises(ValueError):
            collect(self.base)

    def test_reject_nonportable_and_private_archive_names(self):
        for name in (
            "LP-LatentPilot.exe",
            "tools/elsewhere.c",
            "tools/elsewhere.cpp",
            "tools/launcher/unexpected.hpp",
            "../x.py",
            "/x.py",
            "docs//x.md",
            "docs/nul.txt",
            r"LP-Trainer\outside.py",
            "docs/x:stream.md",
            "LP-Trainer/.git/config.json",
            "local/data.json",
            "LP-Canvas/src/.env/private.json",
            "LP-Canvas/token.local.json",
            "LP-Trainer/secret.pem",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_path(name)

    def test_unexpected_launcher_directory_is_reported(self):
        (self.base / "LP-LatentPilot.exe").mkdir()
        with self.assertRaises(ValueError):
            collect(self.base)

    def test_launcher_source_kept_and_only_the_built_root_exe_is_local(self):
        source = "tools/launcher/windows.c"
        file = self.base / source
        file.parent.mkdir(parents=True)
        expected = {}
        for leaf in ("windows.c", "desktop.hpp", "desktop.cpp", "close.cpp", "frame.cpp", "tray.cpp", "editor.cpp", "monitor.cpp", "summary.cpp", "localApi.hpp", "shutdown.cpp", "updates.cpp", "Installer.cs"):
            file.with_name(leaf).write_bytes(b"// UTF-8")
            expected["tools/launcher/" + leaf] = b"// UTF-8"
        (self.base / "LP-LatentPilot.exe").write_bytes(b"MZ\0")
        self.assertEqual(collect(self.base), expected)
        (file.parent / "LP-LatentPilot.exe").write_bytes(b"MZ\0")
        with self.assertRaises(ValueError):
            collect(self.base)

    def test_only_reviewed_inspector_artwork_can_be_archived(self):
        name = "LP-Canvas/public/inspector-idle.png"
        image = (ROOT / name).read_bytes()
        validate_path(name)
        validate_bytes(name, image)
        with self.assertRaises(ValueError):
            validate_path("LP-Canvas/public/sample.png")
        with self.assertRaises(ValueError):
            validate_bytes(name, b"unrelated data")
        for kind in (b"tEXt", b"zTXt", b"iTXt", b"eXIf"):
            chunk = b"\0\0\0\0" + kind + b"\0\0\0\0"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_bytes(name, image[:-12] + chunk + image[-12:])

    def test_reject_unexpected_binary_or_credentials(self):
        for value in (b"\xff", b"x\0", b"hf_" + b"z" * 32, b"ghp_" + b"Z" * 32):
            with self.assertRaises(ValueError):
                validate_bytes("README.md", value)


class SnapshotTests(TempCase):
    files = {"README.md": b"read me", "docs/说明.md": "工作中".encode()}

    def save(self):
        return snapshots.save(self.store, self.files, "新增说明", None)

    def test_pre_rename_archives_keep_their_names_and_restore_alongside_new_ones(self):
        with patch.object(snapshots, "SUITE", "LP-Training-Suite"), patch.object(
            snapshots, "ARCHIVE", "LP-Training-Suite.zip"
        ):
            legacy = self.save()
        archive = legacy / "LP-Training-Suite.zip"
        original = archive.read_bytes()
        current = self.save()
        self.assertEqual(snapshots.snapshots(self.store), [legacy.name, current.name])
        self.assertEqual(snapshots.metadata(current)["project"], "LP-LatentPilot")
        with ZipFile(current / "LP-LatentPilot.zip") as z:
            self.assertTrue(all(n.startswith("LP-LatentPilot/") for n in z.namelist()))
        self.assertEqual(snapshots.load(self.store)[1], self.files)
        restored = snapshots.restore(self.store, legacy.name, self.base / "旧版")
        self.assertEqual(collect(restored), self.files)
        self.assertEqual(archive.read_bytes(), original)

    def test_snapshot_project_must_match_both_the_allowlist_and_zip_prefix(self):
        path = self.save()
        manifest = path / "manifest.json"
        info = json.loads(manifest.read_bytes())
        for name in ("../other", "unknown", "LP-Training-Suite"):
            with self.subTest(project=name), self.assertRaises(ValueError):
                manifest.write_text(json.dumps({**info, "project": name}), encoding="utf8")
                if name == "LP-Training-Suite":
                    (path / snapshots.ARCHIVE).rename(path / (name + ".zip"))
                snapshots.load(self.store)

    def test_roundtrip_rechecks_all_files_and_refuses_overwrite(self):
        first = self.save()
        info, files = snapshots.load(self.store, first.name)
        self.assertEqual(files, self.files)
        self.assertIsNone(info["versions"])
        folder = snapshots.restore(self.store, "latest", self.base / "恢复到这里")
        self.assertEqual(collect(folder), self.files)
        with self.assertRaises(ValueError):
            snapshots.restore(self.store, first.name, folder)
        with self.assertRaises(ValueError):
            snapshots.restore(self.store, first.name, self.store / "copy")
        self.assertEqual(collect(folder), self.files)

    def test_previous_version_survives_interrupted_save(self):
        one = self.save()
        with (
            patch.object(snapshots, "read_archive", side_effect=OSError("模拟中断")),
            self.assertRaises(OSError),
        ):
            self.save()
        self.assertEqual(snapshots.snapshots(self.store), [one.name])
        self.assertEqual(snapshots.load(self.store)[0]["id"], one.name)

    def test_corrupt_archive_is_rejected_before_recovery(self):
        path = self.save()
        (path / snapshots.ARCHIVE).write_bytes(b"damaged")
        target = self.base / "restore"
        with self.assertRaises(ValueError):
            snapshots.restore(self.store, "latest", target)
        self.assertFalse(target.exists())

    def test_unexpected_file_in_manifest_is_detected(self):
        entry = self.save() / "manifest.json"
        info = json.loads(entry.read_bytes())
        info["files"]["new.py"] = "0" * 64
        entry.write_text(json.dumps(info), encoding="utf8")
        with self.assertRaises(ValueError):
            snapshots.load(self.store)

    def test_diff_tracks_addition_deletion_and_change(self):
        edits = {"README.md": b"next", "CHANGELOG.md": b"new"}
        self.assertEqual(
            list(snapshots.changes(edits, self.files)),
            [("A", "CHANGELOG.md"), ("M", "README.md"), ("D", "docs/说明.md")],
        )

    def test_store_never_written_inside_workspace(self):
        with self.assertRaises(ValueError):
            snapshots.outside_tree(ROOT / "local" / "versions")


class CompatibilityTests(TempCase):
    @classmethod
    def setUpClass(cls):
        cls.files = collect()

    def test_pair_is_compatible(self):
        versions = suite_checks.check(self.files)
        caps = json.loads(self.files["LP-Canvas/src/catalog.json"])["capabilities"]
        self.assertEqual(versions["pairs"], len(caps["components"]["compatibility"]))
        self.assertGreater(versions["pairs"], 0)

    def test_current_version_is_visible_in_project_and_component_docs(self):
        versions = suite_checks.check(self.files)
        for page in ("README.md", "README.en.md"):
            with self.subTest(page=page):
                home = self.files[page].decode("utf-8-sig")
                self.assertIn(f"**v{versions['trainer']}**", home)
                for project, key in (("LP-Canvas", "canvas"), ("LP-Trainer", "trainer")):
                    self.assertIn(f"[{project}]({project}/README.md) | {versions[key]} |", home)
        for project, key in (("LP-Canvas", "canvas"), ("LP-Trainer", "trainer")):
            version = versions[key]
            with self.subTest(project=project):
                readme = self.files[f"{project}/README.md"].decode("utf-8-sig")
                changes = self.files[f"{project}/CHANGELOG.md"].decode("utf-8-sig")
                self.assertIn(f"{project} {version}", readme)
                heading = next(line for line in changes.splitlines() if line.startswith("## "))
                self.assertEqual(heading.split()[1], version)

    def test_license_matches_both_components_and_legacy_snapshots_still_open(self):
        pkg = json.loads(self.files["LP-Canvas/package.json"])
        locked = json.loads(self.files["LP-Canvas/package-lock.json"])["packages"][""]
        path = "LP-Trainer/pyproject.toml"
        bundled = "LP-Trainer/licenses/LP-LatentPilot-MIT.txt"
        for name, change in (
            ("root", {"LICENSE": b""}),
            ("copy", {bundled: b""}),
            ("short", {bundled: b"MIT License\n", "LICENSE": b"MIT License\n"}),
            ("packaging", {path: self.files[path].replace(b"licenses/*.txt", b"licenses/*.md")}),
            ("trainer", {path: self.files[path].replace(b'license = "MIT"', b'license = "other"')}),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "MIT"):
                suite_checks.check_license({**self.files, **change}, pkg, locked)
        with self.assertRaisesRegex(ValueError, "MIT"):
            suite_checks.check_license(self.files, pkg, dict(locked, license=None))
        with self.assertRaisesRegex(ValueError, "MIT"):
            suite_checks.check_license(self.files, dict(pkg, license=None), locked)
        suite_checks.check_license({}, {"version": "0.3.2"}, {})

    def test_drift_in_version_catalog_or_contract_is_detected(self):
        versions = suite_checks.check(self.files)
        contract = f"LP-Canvas/tests/contract-v{versions['api']}.json"
        for key, field in (
            ("LP-Canvas/package-lock.json", "version"),
            ("LP-Trainer/schema.json", "fields"),
            ("LP-Trainer/schema.json", "engine_version"),
            (contract, "api"),
        ):
            original = json.loads(self.files[key])
            original[field] = None
            with self.subTest(key=key, field=field), self.assertRaises(ValueError):
                suite_checks.check({**self.files, key: json.dumps(original).encode()})

    def test_reject_staged_gitlinks_conflicts_and_missing_files(self):
        files = {"docs/说明.md": b"x"}
        row = b"100644 " + b"1" * 40 + b" 0\t" + "docs/说明.md".encode() + b"\0"
        suite_checks.check_index_entries(files, row)
        for bad in (b"", row + row, row.replace(b"100644", b"160000"), row.replace(b" 0\t", b" 2\t")):
            with self.assertRaises(ValueError):
                suite_checks.check_index_entries(files, bad)

    def test_manual_tracks_version_catalog_and_labels_offline(self):
        manual = "LP-Canvas/docs/用户节点手册.md"
        version = json.loads(self.files["LP-Canvas/package.json"])["version"]
        stamp = "LP-Canvas/tools/node-manual.sha256.txt"
        for key in (manual, "LP-Canvas/docs/Node-Reference.en.md", "LP-Canvas/src/i18n/en/nodes.json",
                    stamp, "LP-Canvas/src/catalog.json", "LP-Canvas/src/flow/labels.ts"):
            changed = {**self.files, key: b"" if key == stamp else self.files[key] + b"\n"}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "用户节点手册"):
                suite_checks.check(changed)
        with self.assertRaisesRegex(ValueError, "用户节点手册"):
            suite_checks.check_manual(self.files, version + "-test")
        windows = {k: v.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") for k, v in self.files.items()}
        suite_checks.check_manual(windows, version)

    def test_index_check_without_repository_does_not_run_git(self):
        with (
            patch.object(suite_checks, "ROOT", self.base),
            patch.object(subprocess, "check_output") as git,
        ):
            with self.assertRaises(ValueError):
                suite_checks.check_index(self.files)
            git.assert_not_called()

    def test_path_list_only_for_verified_copy_and_wip_can_be_saved(self):
        path = snapshots.save(self.store, self.files, "源码恢复", suite_checks.check(self.files))
        folder = snapshots.restore(self.store, path.name, self.base / "新目录")

        def cli(*args):
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "tools/maintain.py",
                    "--store",
                    str(self.store),
                    *args,
                ],
                cwd=folder,
                capture_output=True,
                encoding="utf8",
                timeout=60,
            )

        first = cli("paths", path.name)
        self.assertEqual(first.returncode, 0, first.stderr)
        names = (folder / "local" / (path.name + ".paths")).read_bytes()
        self.assertEqual(names, b"".join(k.encode() + b"\0" for k in sorted(self.files)))
        (folder / "LP-Canvas/package.json").write_bytes(b"{")
        changed = cli("paths", path.name)
        self.assertNotEqual(changed.returncode, 0)
        wip = cli("save", "尚未完成")
        self.assertEqual(wip.returncode, 0, wip.stderr)
        info, files = snapshots.load(self.store)
        self.assertIsNone(info["versions"])
        self.assertEqual(files["LP-Canvas/package.json"], b"{")
        self.assertFalse((folder / ".git").exists())


if __name__ == "__main__":
    unittest.main()
