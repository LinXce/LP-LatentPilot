"""Focused local API checks. No workers, model loads, real dialogs or shell launches."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lp_service import monitor
from lp_service.run_management import estimate_seconds
from lp_service.store import Store, status
from lp_service.timeline import timeline
from lp_trainer.files import sha256
from lp_trainer.plan import learning_rate

try:
    import httpx
    from lp_service.api import create_app
except ImportError:
    raise unittest.SkipTest("HTTP tests need service and httpx") from None


class RunToolsTests(unittest.IsolatedAsyncioTestCase):
    contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["run_tools"]
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        app = create_app(self.home)
        self.store = Store(self.home)
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:7357/api/v1/"))
        response = await self.client.get("session", headers={"X-LP-Canvas": "1"})
        self.client.headers["X-LP-Session"] = response.json()["token"]

    def add(self, name, seconds=None):
        cfg = dict(output=dict(name=name, parent=str(self.home)), components=dict(base_model="moss", adapter="lora"),
                   runtime=dict(device="cuda"), training=dict(learning_rate=0.0003, schedule="cosine", warmup_steps=4,
                   min_lr_ratio=0.1, save_every=3, save_every_epochs=1, checkpoint_at_end=False),
                   sample=dict(enabled=False, prompts=["a"]))
        rec = dict(target="train", identity=dict(engine="test"), flow=dict(id="first"),
                   config=cfg, plan=dict(total_steps=12, steps_per_epoch=4), start_step=2)
        return self.store.enqueue("request" + name, name, rec, estimate=seconds)

    async def test_cancel_check_cannot_modify_a_queue_item(self):
        case = self.contract["cancel"]
        job = self.add("queue")
        before = self.store.get(job)
        result = await self.client.post(case["path"].format(id=job).lstrip("/"), json=case["request"])
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), case["inactive"])
        self.assertEqual(self.store.get(job), before)

    async def test_order_persists_in_dispatch_monitor_and_protects_running(self):
        a, b, c = [self.add(x, t) for x, t in zip("abc", (45, 60, 30))]
        post = self.client.post
        async def order(before, after):
            return await post("queue/order", json={"expected": before, "order": after})
        self.store.pause(True)
        self.assertEqual((await order([a, b, c], [a, a, b])).status_code, 422)
        view = (await order([a, b, c], [c, b, a])).json()
        self.assertEqual([r["id"] for r in view["waiting"]], [c, b, a])
        self.assertIsNone(view["waiting"][0]["starts_at"])
        self.assertEqual((await order([a, b, c], [b, a, c])).status_code, 409)
        self.assertEqual(monitor.summary(self.store)["run"]["name"], "c")
        self.assertIsNone(self.store.schedule())
        self.store.pause(False)
        self.assertEqual(Store(self.home).schedule()["id"], c)
        view = (await self.client.get("queue/plan")).json()
        self.assertEqual(view["waiting"][-1]["starts_at"] - view["timestamp"], 90)
        self.assertIsNone(self.store.claim(a))
        self.assertTrue(self.store.claim(c))
        self.assertEqual((await order([c, b, a], [a, b, c])).status_code, 409)
        self.assertEqual((await order([b, a], [a, b])).status_code, 200)
        self.assertIsNone(self.store.claim(a))
        self.assertEqual(self.store.schedule()["id"], c)
        self.assertEqual(self.store.page(managed=True)["head"]["id"], c)
        d = self.add("d")
        with self.store.connection(True) as db:
            db.execute("UPDATE runs SET progress=? WHERE id=?", ('{"eta_seconds":15}', c))
        view = (await self.client.get("queue/plan")).json()
        self.assertEqual([r["id"] for r in view["waiting"]], [a, b, d])
        self.assertEqual(view["waiting"][1]["starts_at"] - view["timestamp"], 60)
        self.assertEqual(estimate_seconds(dict(counts=dict(remaining=10), rate=2, timing=dict(save=6))), 11)

    async def test_notes_do_not_touch_training_and_notices_use_terminal_cursor(self):
        a = self.add("first")
        b = self.add("second")
        old = self.store.snapshot(a)
        url = f"runs/{a}/annotation"
        before = self.store.get(a)
        saved = await self.client.post(url, json=self.contract["annotation"])
        self.assertEqual(saved.json(), {"revision": 1, "starred": True, "note": "预热测试"})
        self.assertEqual((await self.client.post(url, json=dict(note="stale", revision=0))).status_code, 409)
        self.assertEqual((await self.client.post(url, json=dict(note="a"*2001, revision=1))).status_code, 422)
        view = (await self.client.get("runs?starred=true&search=预热")).json()
        self.assertEqual([r["id"] for r in view["runs"]], [a])
        self.assertEqual(view["runs"][0]["annotation"], saved.json())
        self.assertEqual(self.store.snapshot(a), old)
        after = self.store.get(a)
        after.pop("annotation")
        self.assertEqual(after, before)
        with self.store.connection(True) as db:
            status(db, a, "succeeded")
        baseline = (await self.client.get("runs?notices=-1&history=true")).json()
        self.assertEqual(baseline["notices"]["items"], [])
        self.assertEqual(baseline["total"], 1)
        with self.store.connection(True) as db:
            status(db, b, "failed")
        since = baseline["notices"]["cursor"]
        view = (await self.client.get(f"monitor?counts=true&notices={since}")).json()["notices"]
        self.assertEqual([r["id"] for r in view["items"]], [b])
        self.assertEqual(self.store.page(notices=view["cursor"])["notices"]["items"], [])
        self.assertNotIn("notices", monitor.summary(self.store))

    async def test_timeline_is_bounded_deduplicated_and_matches_scheduler(self):
        key = self.add("plan")
        view = (await self.client.get(f"runs/{key}/timeline")).json()
        features = (await self.client.get("capabilities")).json()["features"]
        self.assertTrue(set(self.contract["features"]).issubset(features))
        for field, value in self.contract["timeline"].items():
            if field != "rates":
                self.assertEqual(view[field], value)
        self.assertEqual(view["lanes"]["weights"]["count"], 6)
        self.assertEqual(view["lanes"]["states"]["count"], 5)
        self.assertNotIn("images", view["lanes"])
        cfg = self.store.snapshot(key)["config"]
        for step, rate in view["rates"]:
            self.assertEqual(rate, learning_rate(cfg["training"], step, 12))
        cfg["sample"].update(enabled=True, every_epochs=1, every_steps=2, at_start=True, at_end=True)
        huge = timeline(cfg, dict(total_steps=100000000, steps_per_epoch=4), 2)
        self.assertLess(len(huge["rates"]), 110)
        self.assertEqual(huge["lanes"]["images"]["count"], 50000000)

    async def test_directory_and_artifacts_are_run_scoped(self):
        a = self.add("folder")
        url = f"runs/{a}/open-folder"
        directory = self.home / "训练 输出"
        file = directory / "exports" / "one.safetensors"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"abc")
        report = {"exports": [dict(id="sealed", path="exports/one.safetensors", bytes=3, sha256=sha256(file))]}
        with self.store.connection(True) as db:
            status(db, a, "succeeded", directory=str(directory), result=report)
        with (patch("lp_service.workflow_shell.available", return_value=True),
              patch("lp_service.workflow_shell.open_directory") as open_folder,
              patch("lp_service.workflow_shell.reveal") as reveal):
            self.assertEqual((await self.client.post(url, json={})).status_code, 200)
            open_folder.assert_called_once_with(directory)
            self.assertEqual((await self.client.post(url, json={"artifact": "sealed"})).status_code, 200)
            reveal.assert_called_once_with(file)
            file.write_bytes(b"bad")
            self.assertEqual((await self.client.post(url, json={"artifact": "sealed"})).status_code, 409)
            self.assertEqual((await self.client.post(url, json={"path": "C:/"})).status_code, 422)
            self.assertEqual((await self.client.post(url, json={"artifact": "../x"})).status_code, 404)
            directory.rename(self.home / "moved")
            self.assertEqual((await self.client.post(url, json={})).status_code, 409)
            self.assertEqual(open_folder.call_count, 1)
            self.assertEqual(reveal.call_count, 1)

    async def test_live_file_check_is_optional_and_does_not_replace_history(self):
        key = self.add("presence")
        folder = self.home / "测试输出"
        for name in ("exports", "samples", "checkpoints"):
            (folder / name).mkdir(parents=True)
        (folder / "resolved.json").write_text(json.dumps({"run_id": key}))
        (folder / "config.toml").write_text("ok")
        good = folder / "exports/step1.safetensors"
        other = folder / "exports/step2.safetensors"
        good.write_bytes(b"abc")
        other.write_bytes(b"xyz")
        sample = folder / "samples/image.png"
        sample.write_bytes(b"png")

        def item(path, step):
            return dict(id=path.name, path=path.relative_to(folder).as_posix(), step=step,
                        bytes=path.stat().st_size, sha256=sha256(path))

        report = dict(exports=[item(good, 1), item(other, 2)], checkpoints=[],
                      samples=[item(sample, 1)], documents=["config.toml", "workflow.lpflow.json"],
                      metrics={"seconds": 3}, integrity="verified")
        with self.store.connection(True) as db:
            status(db, key, "succeeded", directory=str(folder), result=report)
        path = f"runs/{key}/artifacts"
        other.write_bytes(b"shorter")
        sample.unlink()
        with patch("lp_service.assets.root", side_effect=AssertionError("unexpected scan")):
            self.assertNotIn("file_check", (await self.client.get(path)).json())
            self.assertEqual((await self.client.get(f"runs/{key}")).json()["result"], report)
            await self.client.get("runs?managed=true")
            await self.client.get("monitor?counts=true")
        with patch("lp_service.assets.sha256", side_effect=AssertionError("no weight digest")):
            response = await self.client.get(path + "?check_files=true")
            self.assertEqual(response.status_code, 200)
            checked = response.json()
        self.assertEqual(checked["exports"], report["exports"][:1])
        self.assertEqual(checked["samples"], [])
        self.assertEqual(checked["documents"], ["config.toml"])
        self.assertEqual(checked["file_check"], self.contract["file_check"])
        self.assertEqual(checked["metrics"], report["metrics"])
        self.assertEqual(self.store.get(key)["result"], report)
        other.write_bytes(b"xyz")
        new = (await self.client.get(path + "?check_files=true")).json()
        self.assertEqual(new["exports"], report["exports"])
        other.write_bytes(b"123")
        self.assertEqual((await self.client.get(path + "/" + other.name)).status_code, 409)

    async def test_missing_and_reused_output_paths_do_not_resurrect_old_weights(self):
        key = self.add("replaced")
        folder = self.home / "same"
        report = dict(exports=[dict(id="one", step=3, path="exports/one.safetensors", bytes=3, sha256="abc")])
        with self.store.connection(True) as db:
            status(db, key, "stopped", directory=str(folder), result=report)
        path = f"runs/{key}/artifacts?check_files=true"
        missing = (await self.client.get(path)).json()
        self.assertEqual(missing["exports"], [])
        self.assertEqual(missing["file_check"]["directory"], "unavailable")
        (folder / "exports").mkdir(parents=True)
        (folder / "exports/one.safetensors").write_bytes(b"abc")
        marker = folder / "resolved.json"
        for content in (None, "{}", "not json", json.dumps({"run_id": "different"})):
            if content is not None:
                marker.write_text(content)
            changed = (await self.client.get(path)).json()
            self.assertEqual(changed["exports"], [])
            self.assertEqual(changed["file_check"]["directory"], "unconfirmed")
        with (patch("lp_service.workflow_shell.available", return_value=True),
              patch("lp_service.workflow_shell.open_directory") as open_folder):
            self.assertEqual((await self.client.post(f"runs/{key}/open-folder", json={})).status_code, 409)
            open_folder.assert_not_called()
        self.assertEqual(self.store.get(key)["result"], report)
        marker.write_text(json.dumps({"run_id": key}))
        self.assertEqual((await self.client.get(path)).json()["exports"], report["exports"])

    async def test_file_check_skips_broken_checkpoint_without_reading_tensors(self):
        from lp_trainer.checkpoint import STATE_VERSION, payloads
        from lp_trainer.files import write_json
        from lp_trainer.identity import EXECUTION
        key = self.add("checkpoint")
        folder = self.home / "run"
        folder.mkdir()
        write_json(folder / "resolved.json", {"run_id": key})
        identity = dict(base_model="moss_image_base", adapter="lora",
                        contract={"schema": 1, "model": 1, "adapter": 1})
        checks = []
        for step in (4, 8):
            point = folder / "checkpoints" / f"step_{step}"
            values = dict(state_version=STATE_VERSION, step=step, ema=False, optimizer_name="adamw", run_id=key)
            record = dict(**identity, version="test", environment={"torch": "test"}, components={"dit": "test"},
                          execution=EXECUTION, settings="0"*64, data="1"*64)
            write_json(point / "state.json", dict(**values, identity=record))
            files = {}
            for name in payloads("adamw", False):
                file = point / name
                if name != "state.json":
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_bytes(b"test")
                files[name] = dict(size=file.stat().st_size, sha256=sha256(file))
            manifest = point / "manifest.json"
            write_json(manifest, dict(**identity, **values, files=files))
            checks.append(dict(path=f"checkpoints/step_{step}", id=f"state_{step}", step=step,
                               bytes=manifest.stat().st_size, sha256=sha256(manifest)))
        with self.store.connection(True) as db:
            status(db, key, "stopped", directory=str(folder), result={"checkpoints": checks})
        tensor = folder / "checkpoints/step_8/optimizer/adamw.safetensors"
        tensor.unlink()
        url = f"runs/{key}/artifacts?check_files=true"
        with patch("lp_trainer.checkpoint.sha256", wraps=sha256) as digests:
            view = (await self.client.get(url)).json()
            self.assertEqual(view["checkpoints"], checks[:1])
            self.assertEqual(view["file_check"]["checkpoints"], ["checkpoints/step_8"])
            self.assertTrue(all(c.args[0].name == "state.json" for c in digests.call_args_list))
        tensor.write_bytes(b"test")
        self.assertEqual((await self.client.get(url)).json()["checkpoints"], checks)

    async def test_last_result_after_reordering_uses_finish_order(self):
        first, second = self.add("first"), self.add("second")
        with self.store.connection(True) as db:
            status(db, second, "succeeded")
            status(db, first, "succeeded")
        self.assertEqual(monitor.summary(self.store)["run"]["name"], "first")
        page = (await self.client.get("runs?managed=true")).json()
        self.assertEqual(page["last_finished"], first)
        self.assertEqual(page["runs"][0]["id"], second)

    async def test_pre_upgrade_fifo_jobs_keep_ids_and_submission_data(self):
        a, b = self.add("a"), self.add("b")
        saved = self.store.snapshot(a)
        # Recreate the earlier schema in this test's private temporary database.
        with self.store.connection(True) as db:
            for table in ("queue_order", "run_annotations", "run_completions"):
                db.execute("DROP TABLE " + table)
        migrated = Store(self.home)
        self.assertEqual(migrated.snapshot(a), saved)
        self.assertEqual(migrated.schedule()["id"], a)
        self.assertEqual(migrated.page(managed=True)["head"]["id"], a)
        view = (await self.client.get("queue/plan")).json()
        self.assertIsNone(view["waiting"][1]["starts_at"])
        response = await self.client.post("queue/order", json=dict(expected=[a, b], order=[b, a]))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Store(self.home).schedule()["id"], b)
        self.assertEqual(migrated.snapshot(a), saved)

    async def test_checkpoint_directory_and_cross_run_access(self):
        a, b = self.add("sample"), self.add("other")
        directory = self.home / "local run"
        checkpoint = directory / "checkpoints" / "step_0001"
        checkpoint.mkdir(parents=True)
        manifest = checkpoint / "manifest.json"
        manifest.write_bytes(b"{}")
        report = {"checkpoints": [dict(id="state", path="checkpoints/step_0001", bytes=2, sha256=sha256(manifest))]}
        with self.store.connection(True) as db:
            status(db, a, "succeeded", directory=str(directory), result=report)
        with (patch("lp_service.workflow_shell.available", return_value=True),
              patch("lp_service.workflow_shell.reveal") as reveal):
            for key, expected in ((b, 404), (a, 200)):
                response = await self.client.post(f"runs/{key}/open-folder", json=dict(artifact="state"))
                self.assertEqual(response.status_code, expected)
            reveal.assert_called_once_with(checkpoint)
        with patch("lp_service.workflow_shell.available", return_value=False):
            response = await self.client.post(f"runs/{a}/open-folder", json={})
            self.assertEqual(response.status_code, 403)
