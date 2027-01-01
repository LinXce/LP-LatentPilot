import json
import os
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

try:
    import httpx

    from lp_service.api import create_app
    from lp_service.cache_cleanup import AGES, KINDS
    from lp_service.errors import Problem
    from lp_service.store import Store
    from lp_trainer.files import exclusive_lock, sha256, write_json
except ImportError:
    raise unittest.SkipTest("storage tests require service and httpx") from None


class StorageTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve() / "service"
        app = create_app(self.home)
        self.api = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:7357")
        )
        auth = (await self.api.get("/api/v1/session", headers={"X-LP-Canvas": "1"})).json()
        self.auth = {"X-LP-Session": auth["token"]}
        self.base = self.home / "cache" / "encoding"
        self.url = "/api/v1/storage"
        self.store = Store(self.home)
        self.contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["storage"]
        self.body = {"days": 0, "kinds": list(KINDS)}
        self.stub = dict(config={"output": {"name": "demo"}, "runtime": {"device": "cpu"},
                                  "components": {"base_model": "model", "adapter": "lora"}},
                         identity={"engine": "mock"}, flow={"id": "demo"}, target="train", plan={})
        # Use only this test's simulated device occupancy, including on shared dev hosts.
        self.busy = patch("lp_service.cache_cleanup.occupied", return_value=False)
        self.busy.start()
        self.addCleanup(self.busy.stop)

    def pair(self, code="a", kind="latents", owner="shared", age=50, base=None):
        key = code * 64
        directory = (base or self.base) / kind
        directory.mkdir(parents=True, exist_ok=True)
        tensor = directory / (key + ".safetensors")
        save_file({kind: np.ones((3,), dtype=np.float32)}, tensor, metadata={"key": key})
        meta = tensor.with_suffix(".json")
        write_json(meta, {"key": key, "run_id": owner, "shape": [3],
                          "sha256": sha256(tensor), "dtype": "torch.float32"})
        old = time.time() - age * 86400
        for p in (tensor, meta):
            os.utime(p, (old, old))
        return tensor

    async def post(self, action, params, code=200):
        r = await self.api.post(self.url + "/" + action, headers=self.auth, json=params)
        self.assertEqual(r.status_code, code, r.text[:300])
        return r.json()

    async def plan(self):
        preview = await self.post("preview", self.body)
        self.assertTrue(preview["token"])
        return {"token": preview["token"], "confirm": True}

    async def test_usage_and_scoped_clean(self):
        self.assertEqual(list(AGES), self.contract["ages"])
        self.assertEqual(list(KINDS), self.contract["preview"]["kinds"])
        shared = self.pair()
        recent = self.pair("b", "text", age=2)
        unknown = self.pair("c", "mask", owner="run")
        corrupted = self.pair("d")
        corrupted.write_bytes(b"bad")
        unrecognized = self.base / "text" / "notes.safetensors"
        unrecognized.touch()
        unrelated = self.pair("e", base=self.home / "elsewhere")
        model = self.pair("f", base=self.home / "cache" / "models")
        directory = self.home / "output" / "job"
        private = self.pair("a", owner="run", base=directory / "cache")
        key = self.store.enqueue("one", "digest", self.stub)
        write_json(directory / "resolved.json", {"run_id": key})
        with self.store.connection(True) as db:
            db.execute("UPDATE runs SET status='succeeded', directory=? WHERE id=?", (str(directory), key))
        for kind in ("exports", "samples", "checkpoints"):
            file = directory / kind / "nested" / "demo"
            file.parent.mkdir(parents=True)
            file.write_bytes(b"safe")
        overview = (await self.api.get(self.url)).json()
        self.assertEqual(list(overview["groups"]), self.contract["groups"])
        self.assertEqual(overview["groups"]["private"]["files"], 2)
        self.assertEqual(overview["groups"]["checkpoints"]["bytes"], 4)
        self.assertEqual(overview["runs"][0]["id"], key)
        self.assertGreater(overview["volume"]["total"], 0)
        plan = await self.post("preview", self.contract["preview"])
        self.assertEqual(plan["items"], 1)
        self.assertTrue(shared.is_file())
        new = self.pair("0")
        body = {"token": plan["token"], "confirm": True}
        await self.post("clean", {**body, "confirm": 1}, 422)
        report = await self.post("clean", body)
        self.assertEqual(report, {"items": 1, "files": 2, "bytes": plan["bytes"], "skipped": 0})
        self.assertFalse(shared.exists())
        self.assertFalse(shared.with_suffix(".json").exists())
        await self.post("clean", body, 409)
        for p in (recent, unknown, corrupted, unrecognized, unrelated, model, private, new, file):
            self.assertTrue(p.is_file(), p)

    async def test_no_untrusted_targets_session_or_replaced_files(self):
        self.assertEqual((await self.api.post(self.url + "/preview", json=self.body)).status_code, 403)
        for bad in ({"kinds": ["../models"]}, {"kinds": ["text", "text"]},
                    {"days": False}, {"days": -7}, {"path": str(self.home)}):
            await self.post("preview", {**self.body, **bad}, 422)
        a, b = self.pair(), self.pair("b")
        plan = await self.plan()
        b.with_suffix(".json").write_bytes(b"replaced")
        await self.post("clean", plan, 409)
        self.assertTrue(a.is_file() and b.is_file())
        plan = await self.plan()
        with exclusive_lock(a.parent / ".cache.lock"):
            await self.post("clean", plan, 422)
        self.assertTrue(a.is_file())
        with patch("lp_service.cache_cleanup._TTL", -1):
            expired = await self.plan()
        await self.post("clean", expired, 409)

    async def test_dtype_size_bounds_and_same_stamp_replacement(self):
        a, b = self.pair(), self.pair("b")
        meta = b.with_suffix(".json")
        record = json.loads(meta.read_bytes())
        write_json(meta, {**record, "dtype": "torch.float16"})
        self.assertEqual((await self.post("preview", self.body))["items"], 1)
        write_json(meta, record)
        with patch("lp_service.cache_cleanup._MAX_BYTES", a.stat().st_size):
            info = await self.post("preview", self.body)
            self.assertTrue(info["limited"])
            self.assertEqual(info["bytes"], 0)
        # Simulate a filesystem with coarse timestamps and a same-size edit.
        with patch("lp_service.cache_cleanup.file_stamp", side_effect=lambda s: {
                "size": s.st_size, "mtime_ns": 0}):
            plan = await self.plan()
            raw = b.read_bytes()
            b.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            await self.post("clean", plan, 409)
        self.assertTrue(a.exists() and b.exists())

    async def test_refuse_queued_and_running_even_after_preview(self):
        file = self.pair()
        plan = await self.plan()
        key = self.store.enqueue("two", "digest", self.stub)
        self.store.pause(True)
        self.assertEqual(self.store.active_count(), 1)
        self.assertEqual(self.store.active_count(), self.store.page(active=True)["total"])
        await self.post("clean", plan, 409)
        await self.post("preview", self.body, 409)
        self.store.pause(False)
        self.store.claim(key)
        self.assertEqual(self.store.active_count(), 1)
        await self.post("preview", self.body, 409)
        self.assertTrue(file.exists())

    async def test_no_hardlink_or_redirect_cleanup(self):
        target = self.pair()
        copy = self.home / "outside"
        os.link(target, copy)
        self.assertIsNone((await self.post("preview", self.body))["token"])
        copy.unlink()
        plan = await self.plan()
        target.parent.rename(copy)
        try:
            target.parent.symlink_to(copy, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        await self.post("clean", plan, 422)
        self.assertTrue((copy / target.name).is_file())

    async def test_exclusive_admission_released_on_failure(self):
        connect = self.store.connection

        @contextmanager
        def broken_commit(write):
            with connect(write) as db:
                yield db
                raise OSError("could not commit")

        with (patch.object(self.store, "connection", broken_commit), self.assertRaises(OSError),
              self.store.idle_operation("测速")):
            self.fail("admission failed")
        self.assertFalse(self.store.operation)
        with self.assertRaises(RuntimeError), self.store.idle_operation("测速"):
            with self.assertRaises(Problem):
                self.store.enqueue("a", "digest", self.stub)
            with self.assertRaises(Problem), self.store.idle_operation("清理"):
                self.fail("nested")
            self.assertEqual(self.store.operation, "测速")
            raise RuntimeError("stop")
        self.assertTrue(self.store.enqueue("a", "digest", self.stub))

    async def test_new_device_owner_during_recheck_cancels_clean(self):
        file = self.pair()
        plan = await self.plan()
        with patch("lp_service.cache_cleanup.occupied", side_effect=[False, False, True]):
            await self.post("clean", plan, 409)
        self.assertTrue(file.exists() and file.with_suffix(".json").exists())
        self.assertFalse(self.store.operation)
