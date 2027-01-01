"""Local JSON, service, and Agent must all agree on the same revision."""

import ctypes
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service import workflow_files as files
    from lp_service import workflow_location as locations
    from lp_service import workflow_shell
    from lp_service.errors import Problem
    from lp_service.library import _SCHEMA, Library
    from lp_service.library_order import normalized
    from lp_service.resources import Roots
    from lp_service.store import Store
    from lp_service.workflow_watch import observe
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


def body(name="样例", base="moss_image_base"):
    return {"kind": "workflow", "name": name, "payload": {
        "format": 1, "id": "same-id", "name": name, "target": "", "revision": 3, "edges": [],
        "view": {"x": 0, "y": 0, "zoom": 1.5}, "nodes": [
            {"id": "a", "kind": "model", "version": 1, "x": 0, "y": 1,
             "params": {"components.base_model": base}, "drafts": {"preserved": {"other": 23}}}
        ]}}


class WorkflowFiles(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(tmp).resolve() / "本机 & 桌面, 目录"
        self.roots = Roots(self.home)
        self.store = Store(self.home)
        self.root = self.home / "workflows"
        self.lib = Library(self.store, self.roots)

    def file(self, row):
        return self.root / row["info"]["file"]

    def test_canvas_dimensions_round_trip_separately_from_training_values(self):
        for scale, rows in ((0.65, 1), (1.35, "all"), (2, 8)):
            data = body(f"节点布局 {scale}")
            node = data["payload"]["nodes"][0]
            node.update(card_scale=scale, card_rows=rows, card_width=315)
            row = self.lib.save(data)
            saved = json.loads(self.file(row).read_bytes())["nodes"][0]
            self.assertEqual(saved, node)
            self.assertEqual(saved["params"], {"components.base_model": "moss_image_base"})
        for key, value in (("card_scale", True), ("card_scale", 0.5), ("card_scale", 2.1),
                           ("card_width", -1), ("card_width", 670), ("card_width", "400"),
                           ("card_rows", 0), ("card_rows", 2.5), ("card_rows", "3")):
            data = body()
            data["payload"]["nodes"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(Problem):
                self.lib.save(data)
        self.assertEqual(len(list(self.root.rglob("*" + files.SUFFIX))), 3)

    def test_upgrade_to_portable_project_and_move_project_again(self):
        row = self.lib.save(body())
        content = self.file(row).read_bytes()
        suite = self.home.parent / "项目"
        (suite / "LP-Trainer").mkdir(parents=True)
        (suite / "LP-Trainer" / "pyproject.toml").touch()
        canvas = suite / "LP-Canvas" / "dist"
        canvas.mkdir(parents=True)
        with self.store.connection(True) as db:
            db.execute("DROP TABLE workflow_location")
        with patch.object(Path, "home", return_value=self.home.parent):
            self.assertEqual(locations.default_folder(self.home, canvas), self.root)
            self.assertEqual(locations.default_folder(self.home.parent / ".lp-trainer", canvas),
                             suite / "workflows")
        with patch.object(locations, "default_folder", return_value=suite / "workflows"):
            index = Library(self.store, self.roots).workflows
            self.assertEqual(index.locate(row["id"]).read_bytes(), content)
            self.assertEqual(index.root, suite / "workflows")
            self.assertFalse(self.file(row).exists())
            self.assertEqual(len(list((self.home / "backups").rglob("*" + files.SUFFIX))), 1)
        moved = suite.rename(self.home.parent / "重命名后的项目")
        with patch.object(locations, "default_folder", return_value=moved / "workflows"):
            lib = Library(self.store, self.roots)
            self.assertEqual(lib.workflows.locate(row["id"]), moved / "workflows" / row["info"]["file"])
            self.assertEqual(lib.read(row["id"])["revision"], row["revision"])
        self.assertFalse(suite.exists())

    def test_copied_project_rebinds_only_after_all_indexed_files_are_verified(self):
        row = self.lib.save(body("保留修订"))
        original = self.file(row)
        copy = self.home.parent / "项目副本" / "workflows"
        copy.mkdir(parents=True)
        with patch.object(locations, "default_folder", return_value=copy):
            # Simulate an existing project binding (not the initial upgrade).
            with self.store.connection(True) as db:
                db.execute("UPDATE workflow_location SET generation=2")
            self.assertEqual(Library(self.store, self.roots).workflows.root, self.root)
            shutil.copytree(self.root, copy, dirs_exist_ok=True)
            target = copy / row["info"]["file"]
            target.write_bytes(b"partial")
            self.assertEqual(Library(self.store, self.roots).workflows.root, self.root)
            target.write_bytes(original.read_bytes())
            lib = Library(self.store, self.roots)
            self.assertEqual(lib.workflows.locate(row["id"]), target)
            self.assertEqual(lib.read(row["id"])["revision"], row["revision"])
            self.assertEqual(original.read_bytes(), target.read_bytes())

    def test_retry_first_upgrade_but_keep_explicit_legacy_choice(self):
        row = self.lib.save(body("原件"))
        dest = self.home.parent / "套件" / "workflows"
        collision = dest / row["info"]["file"]
        files.write(collision, b"do not overwrite")
        with self.store.connection(True) as db:
            db.execute("DROP TABLE workflow_location")
        with patch.object(locations, "default_folder", return_value=dest):
            idx = Library(self.store, self.roots).workflows
            self.assertIn("原文件已保留", idx.warning)
            self.assertEqual(idx.root, self.root)
            self.assertEqual(collision.read_bytes(), b"do not overwrite")
            collision.rename(dest / "other.json")
            idx = Library(self.store, self.roots).workflows
            self.assertEqual(idx.root, dest)
            self.assertEqual(idx.warning, "")
            locations.change(idx, self.root, idx.generation)
            self.assertEqual(Library(self.store, self.roots).workflows.root, self.root)
            self.assertTrue(self.file(row).exists())
            for path in [dest.parent, dest / "nested"]:
                with self.subTest(path=path), self.assertRaisesRegex(Problem, "默认工作流目录"):
                    locations.change(idx, path, idx.generation)

    def test_directory_change_preserves_revisions_updates_agent_and_rebinds_observer(self):
        row = self.lib.save(body("原始"))
        self.lib.visit(row)
        item = self.lib.read(row["id"])
        original = self.file(row).read_bytes()
        dest = self.home.parent / "新目录"
        dest.mkdir()
        unrelated = self.root / "其他文件.json"
        unrelated.write_bytes(b"original")
        stale = Library(self.store, self.roots, initialize=False)
        idx = self.lib.workflows
        with observe(idx):
            result = locations.change(idx, dest, idx.generation)
            self.assertEqual((result["moved"], result["kept"]), (1, 0))
            self.assertEqual((Path(result["backup"]) / row["info"]["file"]).read_bytes(), original)
            self.assertEqual(self.lib.read(row["id"]), item)
            self.assertEqual(unrelated.read_bytes(), b"original")
            self.assertFalse(self.file(row).exists())
            with self.assertRaisesRegex(Problem, "已在其他窗口更改"):
                stale.save(body("不能写入旧目录"))
            with self.assertRaisesRegex(Problem, "已在其他窗口更改"):
                stale.remove(row)
            agent = Library(self.store, self.roots, initialize=False)
            self.assertEqual(agent.workflows.locate(row["id"]), dest / row["info"]["file"])
            edited = agent.save({**body("新名字"), "id": row["id"], "revision": row["revision"]})
            self.assertEqual(self.lib.read(row["id"])["revision"], row["revision"] + 1)
            self.assertTrue((dest / edited["info"]["file"]).exists())
            files.write(dest / ("外部" + files.SUFFIX), files.encode(body("外部")["payload"]))
            until = time.monotonic() + 8
            while time.monotonic() < until and not self.lib.listing("workflow", "外部")["total"]:
                time.sleep(0.1)
            self.assertEqual(self.lib.listing("workflow", "外部")["total"], 1)
            locations.change(idx, self.root, idx.generation)
            self.assertEqual(self.lib.listing("workflow")["total"], 2)
        self.assertFalse(idx.observed)
        self.assertTrue((self.root / edited["info"]["file"]).exists())

    def test_location_rejects_conflicts_and_recovers_unplugged_directory(self):
        row = self.lib.save(body("不能覆盖"))
        data = self.file(row).read_bytes()
        dest = self.home.parent / "移动盘"
        target = dest / row["info"]["file"]
        files.write(target, b"untouched")
        idx = self.lib.workflows
        for path in [self.root, self.root / "nested", self.home, self.home / "backups", dest]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                locations.change(idx, path, idx.generation)
        self.assertEqual(self.file(row).read_bytes(), data)
        self.assertEqual(target.read_bytes(), b"untouched")
        target.write_bytes(data)
        locations.change(idx, dest, idx.generation)
        recovered = dest.rename(self.home.parent / "恢复")
        reloaded = Library(self.store, self.roots)
        with self.assertRaisesRegex(Problem, "不可用"):
            reloaded.listing("workflow")
        with self.assertRaises(Problem):
            locations.change(reloaded.workflows, self.root, idx.generation)
        locations.change(reloaded.workflows, recovered, idx.generation)
        self.assertEqual(reloaded.read(row["id"])["revision"], row["revision"])
        self.assertFalse(dest.exists())

    def test_failed_migration_cannot_switch_active_location_or_lose_original(self):
        rows = [self.lib.save(body(k)) for k in ["A", "B"]]
        dest = self.home.parent / "新位置"
        dest.mkdir()
        idx = self.lib.workflows
        publish = files.write

        def stop(path, data):
            if path == dest / rows[1]["info"]["file"]:
                raise OSError("disk full")
            publish(path, data)

        with patch.object(files, "write", side_effect=stop), self.assertRaises(OSError):
            locations.change(idx, dest, idx.generation)
        self.assertEqual(idx.root, self.root)
        self.assertTrue(all(self.file(r).exists() for r in rows))
        self.assertEqual(Library(self.store, self.roots).workflows.root, self.root)
        result = locations.change(idx, dest, idx.generation)
        self.assertEqual(result["moved"], 2)
        self.assertEqual(self.lib.listing("workflow")["total"], 2)

    def test_migration_is_verified_idempotent_and_handles_collisions(self):
        legacy = self.home / "legacy"
        roots = Roots(legacy)
        store = Store(legacy)
        originals = {}
        with store.connection(True) as db:
            db.executescript(_SCHEMA)
            for base, name in (("anima", "A/B"), ("krea2", "CON"), ("moss_image_sft", "已有文件"),
                               ("moss_image_base", "A:B")):
                key = uuid.uuid4().hex
                flow = body(name, base)["payload"]
                originals[key] = flow
                db.execute("INSERT INTO library VALUES(?,?,?,?,?,?,?,?)",
                           (key, "workflow", name, normalized(name), 6, 1234, "{}", json.dumps(flow)))
        occupied = legacy / "workflows" / "MOSS" / "已有文件.lpflow.json"
        occupied.parent.mkdir(parents=True)
        occupied.write_bytes(b"foreign")
        for _ in range(2):
            lib = Library(store, roots)
            rows = lib.listing("workflow")["items"]
            self.assertEqual(len(rows), 4)
            self.assertEqual({r["id"] for r in rows}, set(originals))
            for r in rows:
                path = lib.workflows.locate(r["id"])
                self.assertTrue(path.is_relative_to(legacy / "workflows"))
                self.assertEqual(json.loads(path.read_bytes()), originals[r["id"]])
                self.assertEqual((r["revision"], r["updated"]), (6, 1234))
                self.assertEqual(lib.read(r["id"])["payload"], originals[r["id"]])
        self.assertEqual(occupied.read_bytes(), b"foreign")
        self.assertEqual(len(list((legacy / "workflows").rglob("*" + files.SUFFIX))), 5)
        backups = list((legacy / "backups").glob("*.sqlite3"))
        self.assertEqual(len(backups), 1)
        with closing(sqlite3.connect(backups[0])) as db:
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual({r[0]: json.loads(r[1]) for r in db.execute("SELECT id,payload FROM library")},
                             originals)

    def test_failed_migration_preserves_all_database_rows_and_retries_cleanly(self):
        with self.store.connection(True) as db:
            for name in ("A", "B"):
                db.execute("INSERT INTO library(id,kind,name,normalized,revision,updated,info,payload) "
                           "VALUES(?,?,?,?,?,?,?,?)", (uuid.uuid4().hex, "workflow", name,
                           normalized(name), 7, 1234, "{}", json.dumps(body(name)["payload"])))
        real = files.write
        count = 0

        def fail(path, data):
            nonlocal count
            count += 1
            if count == 2:
                raise OSError("disk full")
            real(path, data)

        with patch.object(files, "write", side_effect=fail), self.assertRaises(OSError):
            Library(self.store, self.roots)
        with self.store.connection() as db:
            for row in db.execute("SELECT payload,file_path FROM library"):
                self.assertIsNone(row["file_path"])
                self.assertIn("nodes", json.loads(row["payload"]))
        lib = Library(self.store, self.roots)
        self.assertEqual(lib.listing("workflow")["total"], 2)
        self.assertEqual(len(list(self.root.rglob("*" + files.SUFFIX))), 2)

    def test_watcher_does_not_remove_database_only_rows_from_an_older_agent(self):
        key = uuid.uuid4().hex
        flow = body("旧版条目")["payload"]
        with self.store.connection(True) as db:
            db.execute("INSERT INTO library(id,kind,name,normalized,revision,updated,info,payload) "
                       "VALUES(?,?,?,?,?,?,?,?)", (key, "workflow", flow["name"], normalized(flow["name"]),
                       3, 1234, "{}", json.dumps(flow)))
        self.lib.workflows.sync()
        with self.assertRaisesRegex(Problem, "完成迁移"):
            self.lib.read(key)
        with self.assertRaisesRegex(Problem, "完成迁移"):
            self.lib.remove({"id": key, "revision": 3})
        reopened = Library(self.store, self.roots)
        self.assertEqual(reopened.read(key)["payload"], flow)

    def test_only_file_has_payload_rebuild_uses_no_database_document(self):
        row = self.lib.save(body())
        with self.store.connection(True) as db:
            self.assertEqual(db.execute("SELECT payload FROM library").fetchone()[0], "{}")
            db.execute("DELETE FROM library WHERE kind='workflow'")
        lib = Library(self.store, self.roots)
        rebuilt = lib.listing("workflow", "moss")["items"][0]
        self.assertEqual(rebuilt["info"]["file"], row["info"]["file"])
        self.assertEqual(lib.read(rebuilt["id"])["payload"], body()["payload"])

    def test_external_edit_same_timestamp_protects_against_stale_save_and_remove(self):
        row = self.lib.save(body())
        file = self.file(row)
        st = file.stat()
        changed = file.read_bytes().replace(b"23", b"27")
        file.write_bytes(changed)
        os.utime(file, ns=(st.st_atime_ns, st.st_mtime_ns))
        for operation in (self.lib.save, self.lib.remove):
            with self.assertRaises(Problem) as error:
                operation({**body(), **row})
            self.assertEqual(error.exception.status, 409)
            self.assertEqual(file.read_bytes(), changed)
        updated = self.lib.read(row["id"])
        self.assertEqual(updated["revision"], row["revision"] + 1)
        self.assertEqual(updated["payload"], json.loads(changed))

    def test_rename_move_copy_and_delete_shared_graph_ids(self):
        first = self.lib.save(body())
        other = self.lib.save(body("副本"))
        new = self.root / "外部编辑" / "我的工作流.lpflow.json"
        new.parent.mkdir()
        self.file(first).rename(new)
        self.assertEqual(self.lib.workflows.locate(first["id"]), new)
        self.assertEqual(self.lib.workflows.locate(other["id"]), self.file(other))
        current = self.lib.read(first["id"])
        self.assertEqual(current["name"], "我的工作流")
        self.assertEqual(current["payload"]["name"], current["name"])
        self.assertEqual(self.lib.listing("workflow", "wbbj")["total"], 1)
        copy = new.with_name("复制.lpflow.json")
        copy.write_bytes(new.read_bytes())
        self.assertEqual(self.lib.listing("workflow")["total"], 3)
        self.assertEqual(self.lib.workflows.locate(first["id"]), new)
        saved = self.lib.save({**current, "name": "重命名"})
        self.assertFalse(new.exists())
        self.assertEqual(self.file(saved).parent, new.parent)
        self.assertEqual(self.file(saved).name, "重命名.lpflow.json")
        self.assertEqual(json.loads(self.file(saved).read_bytes())["name"], "重命名")
        self.lib.remove(saved)
        self.assertFalse(self.file(saved).exists())
        self.assertTrue(copy.exists())
        backup = self.home / "backups" / "workflows" / (saved["id"] + files.SUFFIX)
        self.assertEqual(json.loads(backup.read_bytes())["name"], "重命名")
        self.assertEqual(Library(self.store, self.roots).listing("workflow")["total"], 2)
        copy.unlink()
        self.assertEqual(self.lib.listing("workflow")["total"], 1)

    def test_incremental_scan_and_malformed_documents(self):
        row = self.lib.save(body())
        other = self.lib.save(body("另一个"))
        with patch.object(files, "read_bytes", side_effect=AssertionError("no graph reads")):
            self.assertEqual(self.lib.listing("workflow")["total"], 2)
        with observe(self.lib.workflows), patch.object(files, "directory", side_effect=AssertionError("scan")):
            self.assertEqual(self.lib.listing("workflow", "MOSS")["total"], 2)
            self.assertEqual(self.lib.listing("workflow", offset=50)["items"], [])
        path = self.file(row)
        original = path.read_bytes()
        for bad in (b"{", b'{"name":"x","name":"y"}', b"x" * (files.LIMIT + 1)):
            path.write_bytes(bad)
            self.assertEqual(self.lib.read(other["id"])["name"], "另一个")
            with self.assertRaises(Problem):
                self.lib.save({**row, "payload": body()["payload"]})
            self.assertEqual(path.read_bytes(), bad)
        path.write_bytes(original)
        self.assertEqual(self.lib.read(row["id"])["payload"], body()["payload"])

    def test_move_preserves_revision_and_later_edit_keeps_explorer_name(self):
        row = self.lib.save(body("原名称"))
        path = self.file(row)
        folder = self.root / "新建的分组"
        folder.mkdir()
        new = path.rename(folder / path.name)
        self.assertEqual(self.lib.workflows.locate(row["id"]), new)
        self.assertEqual(self.lib.read(row["id"])["revision"], row["revision"])
        updated = self.lib.save({**row, "payload": body("原名称")["payload"]})
        self.assertEqual(self.file(updated), new)
        moved = new.rename(folder / "另一个名字.lpflow.json")
        self.assertEqual(self.lib.read(row["id"])["name"], "另一个名字")
        flow = json.loads(moved.read_bytes())
        flow["note"] = "外部修改"
        moved.write_bytes(files.encode(flow))
        self.assertEqual(self.lib.read(row["id"])["name"], "另一个名字")
        flow["name"] = "编辑器新标题"
        moved.write_bytes(files.encode(flow))
        self.assertEqual(self.lib.read(row["id"])["name"], "编辑器新标题")

    def test_file_identity_survives_two_moves_with_shared_graph_id(self):
        first = self.lib.save(body("名称 1"))
        second = self.lib.save(body("名称 2"))
        first_file = self.file(first).rename(self.root / "a.lpflow.json")
        second_file = self.file(second).rename(self.root / "b.lpflow.json")
        first_file.write_bytes(files.encode({**body("名称 1")["payload"], "note": "修改内容"}))
        self.assertEqual(self.lib.workflows.locate(first["id"]), first_file)
        self.assertEqual(self.lib.workflows.locate(second["id"]), second_file)

    def test_save_as_never_clobbers_an_existing_or_outside_file(self):
        first = self.lib.save(body("版本/A"))
        before = self.file(first).read_bytes()
        with self.assertRaises(Problem) as conflict:
            self.lib.save(body("版本:A"))
        self.assertEqual(conflict.exception.status, 409)
        self.assertEqual(self.file(first).read_bytes(), before)
        self.assertIn("文件名", str(conflict.exception))
        for name in ("../a", r"..\b", r"D:\temp\q", "COM1", "CON.txt", "a" * 119, "画" * 110):
            saved = self.lib.save(body(name))
            self.assertEqual(self.file(saved).parent, self.root / "MOSS")
            self.assertEqual(json.loads(self.file(saved).read_bytes())["name"], name)
        for bad in ("../a.lpflow.json", "C:/test.lpflow.json", "/x.lpflow.json", "A:stream.lpflow.json"):
            with self.assertRaises(Problem):
                files.resolve(self.root, bad)

    def test_backup_failure_and_racing_writers_leave_one_complete_version(self):
        row = self.lib.save(body())
        path = self.file(row)
        original = path.read_bytes()
        with patch.object(files, "backup", side_effect=OSError("full")), self.assertRaises(OSError):
            self.lib.save({**row, "name": "改名", "payload": body()["payload"]})
        self.assertEqual(path.read_bytes(), original)
        agent = Library(Store(self.home, initialize=False), self.roots, initialize=False)

        def save(lib, note):
            try:
                return lib.save({**row, "payload": {**body()["payload"], "note": note}})
            except Problem as error:
                self.assertEqual(error.status, 409)
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(save, (agent, self.lib), ("a", "b")))
        self.assertEqual(sum(bool(r) for r in results), 1)
        current = self.lib.read(row["id"])
        self.assertEqual(current["revision"], 2)
        self.assertEqual(current["payload"], json.loads(path.read_bytes()))
        backup = self.home / "backups" / "workflows" / (row["id"] + files.SUFFIX)
        self.assertEqual(backup.read_bytes(), original)

    @unittest.skipUnless(sys.platform == "win32", "Windows shell")
    def test_native_pidl_is_for_the_file_with_spaces_commas_and_unicode(self):
        row = self.lib.save(body("训练 & 试验, 001"))
        path = self.file(row)
        def intercept(shell, item):
            buf = ctypes.create_unicode_buffer(32768)
            self.assertTrue(ctypes.windll.shell32.SHGetPathFromIDListW(item, buf))
            self.assertEqual(Path(buf.value), path)
        with patch.object(workflow_shell, "_select", side_effect=intercept) as select:
            workflow_shell.reveal(path)
            select.assert_called_once()

    @unittest.skipUnless(sys.platform == "win32", "Windows directory notifications")
    def test_background_watcher_indexes_new_files_without_api_polling(self):
        with observe(self.lib.workflows):
            limit = time.monotonic() + 4
            path = self.root / "后台.lpflow.json"
            while time.monotonic() < limit:
                files_data = files.encode(body("后台")["payload"])
                path.write_bytes(files_data)
                time.sleep(.28)
                with self.store.connection() as db:
                    if db.execute("SELECT 1 FROM library WHERE name='后台'").fetchone():
                        return
            self.fail("native directory notification not received")
