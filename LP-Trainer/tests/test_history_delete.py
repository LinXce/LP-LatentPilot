"""History deletion only ever touches an isolated test database."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_service.errors import Problem
from lp_service.history import make_start, verify_origin
from lp_service.history_delete import remove
from lp_service.resources import Roots
from lp_service.run_management import annotate
from lp_service.store import FINAL, Store, status
from lp_trainer.files import sha256, write_json

try:
    import httpx
    from lp_service.api import create_app
except ImportError:
    raise unittest.SkipTest("HTTP tests need the local service and httpx") from None


class DeleteHistory(unittest.IsolatedAsyncioTestCase):
    contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["run_tools"]["deletion"]

    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        app = create_app(self.home)
        self.store = Store(self.home)
        self.roots = Roots(self.home)
        self.store.pause(True)
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:7357/api/v1/"))
        session = await self.client.get("session", headers={"X-LP-Canvas": "1"})
        self.client.headers["X-LP-Session"] = session.json()["token"]
        self.request = 0

    def record(self, name):
        cfg = dict(output=dict(name=name, parent=str(self.home / "output")),
                   components=dict(base_model="moss_image_base", adapter="lora"),
                   training=dict(extra_steps=0), runtime=dict(device="cpu"),
                   sample=dict(prompts=["private text"]))
        return dict(config=cfg, flow=dict(id="original", nodes=[dict(id="private")]),
                    native="private native", target="train", plan=dict(total_steps=12), documents=1,
                    identity=dict(engine="test"), sources={})

    def add(self, name="同名", state="succeeded"):
        self.request += 1
        job = self.store.enqueue(f"request-{self.request:012}", "digest", self.record(name))
        if state != "queued":
            with self.store.connection(True) as db:
                db.execute("INSERT INTO positions VALUES(?,?,?)", (job, "train", 185))
                status(db, job, state)
        return job

    async def preview(self, selection, expected=200):
        response = await self.client.post(self.contract["preview"].lstrip("/"), json=selection)
        self.assertEqual(response.status_code, expected, response.text[:350])
        return response.json()

    async def delete(self, selection, preview, expected=200):
        response = await self.client.post(self.contract["delete"].lstrip("/"),
                                          json=dict(selection=selection, confirm=preview["digest"]))
        self.assertEqual(response.status_code, expected, response.text[:350])
        return response.json()

    async def test_all_pages_respect_search_stars_exceptions_and_busy_jobs(self):
        keep = self.add("Another", "failed")
        active = [self.add("Style", state) for state in ("queued", "starting", "running", "stopping", "verifying")]
        ids = [self.add("Style " + str(i), FINAL[i % len(FINAL)]) for i in range(35)]
        note = self.add("名称不匹配")
        annotate(self.store, note, dict(revision=0, note="Style in note", starred=True))
        annotate(self.store, active[0], dict(revision=0, starred=True))
        snapshot = [self.store.get(key) for key in active]
        query = dict(self.contract["all"], search="sTYle")
        starred = await self.preview(dict(query, starred=True))
        self.assertEqual(starred["ids"], [note])
        query["exclude"] = ids[:2]
        plan = await self.preview(query)
        self.assertEqual(set(plan["ids"]), {*ids[2:], note})
        self.assertEqual(plan["starred"], 1)
        self.assertEqual(len(plan["examples"]), 3)
        self.assertNotIn("private", json.dumps(plan))
        saved = self.store.page(managed=True, notices=-1)
        result = await self.delete(query, plan)
        self.assertEqual(result["deleted"], len(plan["ids"]))
        self.assertEqual([self.store.get(k) for k in active], snapshot)
        after = Store(self.home).page(100, managed=True, notices=saved["notices"]["cursor"])
        self.assertTrue(after["paused"])
        self.assertEqual({r["id"] for r in after["runs"]}, {keep, *active, *ids[:2]})
        self.assertEqual(after["active"], len(active))
        self.assertGreater(after["history_revision"], saved["history_revision"])
        self.assertEqual(after["notices"]["cursor"], saved["notices"]["cursor"])
        self.assertEqual(after["notices"]["items"], [])
        with self.store.connection() as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            for table, col in (("events", "run"), ("submissions", "id"), ("positions", "run"),
                               ("run_annotations", "run"), ("run_completions", "run"), ("runs", "id")):
                self.assertFalse(db.execute(f"SELECT 1 FROM {table} WHERE {col}=?", (note,)).fetchone())
        self.assertEqual((await self.client.get("runs/" + note)).status_code, 404)
        self.assertEqual((await self.client.get(f"runs/{note}/snapshot")).status_code, 404)
        self.assertEqual((await self.client.get(f"runs/{note}/events")).status_code, 404)
        self.assertEqual((await self.client.get("runs?sampling=true")).json()["total"], 3)

    async def test_filter_counts_only_removable_favorites_across_pages(self):
        for state in ("queued", "succeeded", "canceled"):
            key = self.add(state, state)
            annotate(self.store, key, dict(revision=0, starred=True))
        favorite = (await self.client.get("runs?starred=true&limit=1")).json()
        self.assertEqual((favorite["total"], favorite["deletable_count"]), (3, 2))
        self.assertEqual(len(favorite["runs"]), 1)
        pending = (await self.client.get("runs?starred=true&search=queued")).json()
        self.assertEqual((pending["total"], pending["deletable_count"]), (1, 0))
        self.assertEqual(self.store.page(history=True)["deletable_count"], 2)
        self.assertNotIn("deletable_count", self.store.page())

    async def test_choice_source_is_gone_after_deletion(self):
        key = self.add()
        path = f"runs/{key}/snapshot?digest_only=true"
        brief = (await self.client.get(path)).json()
        self.assertEqual(set(brief), {"snapshot_digest"})
        self.assertRegex(brief["snapshot_digest"], "^[0-9a-f]{64}$")
        selection = {"ids": [key]}
        await self.delete(selection, await self.preview(selection))
        self.assertEqual((await self.client.get(path)).status_code, 404)

    async def test_no_implicit_all_and_no_partial_deletion(self):
        key, other, live = self.add(), self.add(), self.add("active", "queued")
        for body in ({}, {"all": True}, {"all": 1}, {"ids": []}, {"ids": [key, key]},
                     {"ids": [key, True]}, {"ids": [key], "directory": "x"},
                     dict(self.contract["all"], search="a"*121), dict(self.contract["all"], starred=1)):
            await self.preview(body, 422)
        await self.preview({"ids": [key, live]}, 409)
        await self.preview({"ids": [key, "0" * 32]}, 409)
        plan = await self.preview({"ids": [key]})
        self.assertEqual(plan["ids"], [key])
        self.assertEqual(len(plan["digest"]), 64)
        await self.delete({"ids": [other]}, plan, 409)
        await self.delete({"ids": [key, live]}, plan, 409)
        await self.delete({"ids": [key]}, {"digest": ""}, 422)
        self.assertEqual(self.store.page()["total"], 3)
        self.assertEqual((await self.delete({"ids": [key]}, plan))["deleted"], 1)
        self.assertEqual(self.store.get(other)["name"], "同名")
        self.assertEqual(self.store.get(live)["status"], "queued")
        await self.delete({"ids": [key]}, plan, 409)

    async def test_confirmation_invalidated_by_new_terminal_or_annotation_change(self):
        a = self.add()
        b = self.add(state="queued")
        selection = self.contract["all"]
        before = await self.preview(selection)
        with self.store.connection(True) as db:
            status(db, b, "canceled")
        await self.delete(selection, before, 409)
        before = await self.preview(selection)
        annotate(self.store, a, dict(revision=0, starred=True))
        await self.delete(selection, before, 409)
        self.assertEqual(self.store.page(history=True)["total"], 2)
        self.assertEqual(self.store.page(starred=True)["total"], 1)

    async def test_more_than_two_sql_chunks_rollback_and_retry(self):
        source = self.record("large history")
        ids = self.store.enqueue_many("batch-large", "digest", [source] * 815)
        with self.store.connection(True) as db:
            for job in ids[:-1]:
                status(db, job, "canceled")
            # Fail in the second chunk, after the first 400 DELETEs.
            db.execute(f"""CREATE TRIGGER blocked BEFORE DELETE ON runs WHEN old.id='{ids[510]}'
                        BEGIN SELECT raise(ABORT, 'interrupted'); END""")
        selected = dict(ids=ids[:-1])
        receipt = await self.preview(selected)
        self.assertEqual(len(receipt["ids"]), 814)
        with self.assertRaises(sqlite3.IntegrityError):
            remove(self.store, dict(selection=selected, confirm=receipt["digest"]))
        with self.store.connection(True) as db:
            db.execute("DROP TRIGGER blocked")
            self.assertEqual(db.execute("SELECT count(*) FROM retired_runs").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT count(*) FROM submissions").fetchone()[0], 815)
            self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 815)
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
        self.assertEqual((await self.preview(selected)), receipt)
        result = await self.delete(selected, receipt)
        self.assertEqual(result, dict(deleted=814, revision=814))
        self.assertEqual(self.store.page()["runs"][0]["id"], ids[-1])

    async def test_another_client_changes_record_while_bindings_prepared(self):
        key = self.add()
        scope = {"ids": [key]}
        plan = await self.preview(scope)

        def change(_row):
            annotate(self.store, key, dict(revision=0, note="keep"))
            return None, None

        with patch("lp_service.history_delete.binding", side_effect=change):
            await self.delete(scope, plan, 409)
        self.assertEqual(self.store.page(managed=True)["history_revision"], 0)
        self.assertEqual(self.store.get(key)["annotation"]["note"], "keep")

    async def test_partial_batch_deletion_cannot_replay_old_admission_or_duplicate_other_members(self):
        req = "existing-request"
        records = [self.record("one"), self.record("two")]
        keys = self.store.enqueue_many(req, "batch", records)
        with self.store.connection(True) as db:
            status(db, keys[1], "canceled")
        pick = {"ids": [keys[1]]}
        await self.delete(pick, await self.preview(pick))
        store = Store(self.home)
        with self.assertRaises(Problem) as exc:
            store.enqueue_many(req, "batch", records)
        self.assertEqual(exc.exception.status, 410)
        self.assertEqual(store.page()["total"], 1)
        with store.connection(True) as db:
            status(db, keys[0], "canceled")
        await self.delete(self.contract["all"], await self.preview(self.contract["all"]))
        with self.assertRaises(Problem) as exc:
            store.enqueue(req, "other", records[0])
        self.assertEqual(exc.exception.status, 410)
        self.assertEqual(store.page()["total"], 0)
        self.assertIsNone(store.page(managed=True)["last_finished"])

    async def test_keep_local_files_and_validated_origin_without_exposing_deleted_snapshot(self):
        key = self.add(state="queued")
        folder = self.home / "output" / "sample"
        (folder / "exports").mkdir(parents=True)
        point = folder / "checkpoints" / "step_4"
        point.mkdir(parents=True)
        write_json(folder / "resolved.json", dict(run_id=key))
        weights = folder / "exports" / "weights.safetensors"
        manifest = point / "manifest.json"
        for f in (weights, manifest, folder / "config.toml", folder / "workflow.lpflow.json", folder / "sample.png"):
            f.write_bytes(b"unchanged")

        def item(path, asset, file):
            return dict(id=asset, path=path.relative_to(folder).as_posix(), step=4, inspect_only=False,
                        bytes=file.stat().st_size, sha256=sha256(file))

        report = dict(exports=[item(weights, "w", weights)], checkpoints=[item(point, "s", manifest)],
                      metrics=dict(secret="private statistics"), samples=[])
        with self.store.connection(True) as db:
            status(db, key, "stopped", directory=str(folder), result=report)
        graphs = [make_start(self.store, self.roots, key, "weights", "w"),
                  make_start(self.store, self.roots, key, "state", "s")]
        before = {f: f.read_bytes() for f in folder.rglob("*") if f.is_file()}
        pick = {"ids": [key]}
        await self.delete(pick, await self.preview(pick))
        self.assertEqual({f: f.read_bytes() for f in folder.rglob("*") if f.is_file()}, before)
        self.assertEqual((await self.client.get(f"runs/{key}/artifacts")).status_code, 404)
        with self.store.connection() as db:
            binding = db.execute("SELECT binding FROM retired_runs WHERE run=?", (key,)).fetchone()[0]
            self.assertNotIn("private", binding)
        for node in graphs:
            verify_origin(self.roots, node)
        weights.write_bytes(b"replaced!")
        with self.assertRaises(Problem):
            verify_origin(self.roots, graphs[0])
        write_json(folder / "resolved.json", dict(run_id="foreign"))
        with self.assertRaises(Problem):
            verify_origin(self.roots, graphs[1])
