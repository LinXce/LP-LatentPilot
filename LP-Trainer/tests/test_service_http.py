import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import httpx

    from lp_service.api import create_app
except ImportError:
    raise unittest.SkipTest("HTTP tests need service and httpx") from None


class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = self.app = create_app(Path(tmp.name))
        await self.enterAsyncContext(app.router.lifespan_context(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:7357")
        )

    async def session(self):
        r = await self.client.get("/api/v1/session", headers={"X-LP-Canvas": "1"})
        self.assertEqual(r.status_code, 200)
        return {"X-LP-Session": r.json()["token"]}

    async def test_restrict_origin_and_writes(self):
        get = self.client.get
        self.assertEqual((await get("/api/v1/resources")).status_code, 403)
        self.assertEqual((await get("/api/v1/session")).status_code, 403)
        for key, val in [
            ("host", "wrong.test"),
            ("origin", "https://example.org"),
            ("sec-fetch-site", "cross-site"),
        ]:
            self.assertEqual(
                (await get("/api/v1/session", headers={"X-LP-Canvas": "1", key: val})).status_code, 403
            )
        auth = await self.session()
        response = await get("/api/v1/capabilities")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        url = "/api/v1/checks"
        self.assertEqual((await self.client.post(url, json={})).status_code, 403)
        self.assertEqual((await self.client.post(url, content="{}", headers=auth)).status_code, 415)
        self.assertEqual((await self.client.post(url, json={"scope": "bad"}, headers=auth)).status_code, 422)
        self.assertEqual(
            (await self.client.post(url, json={"x": "a" * (2**21)}, headers=auth)).status_code, 413
        )
        self.assertEqual((await get("/api/v1/checks/no-session")).status_code, 409)
        reply = await self.client.post("/api/v1/resources/pick", json={"role": "output"}, headers=auth)
        self.assertEqual(reply.status_code, 403)

    async def test_model_manager_needs_session_and_rechecks_the_preview(self):
        spec = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["model_manager"]
        route = "/api/v1" + spec["path"]
        self.assertEqual((await self.client.get(route + "/download")).status_code, 403)
        self.assertEqual((await self.client.post(route + "/pick", json={})).status_code, 403)
        auth = await self.session()
        caps = (await self.client.get("/api/v1/capabilities", headers=auth)).json()
        self.assertTrue(caps["model_manager"])
        self.assertEqual(caps["quantization_modes"], spec["quantization_modes"])
        self.assertEqual(caps["text_quantization_modes"], spec["text_quantization_modes"])
        with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
            async def post(path, body):
                return await self.client.post(route + path, headers=auth, json=body)
            self.assertEqual((await post("/pick", {})).status_code, 403)
            self.assertEqual((await post("/scan", spec["scan"])).status_code, 422)
            packages = (await self.client.get(route + "/packages", headers=auth)).json()
            self.assertEqual(len(packages["bases"]), 4)
            body = spec["preview_download"]
            review = (await post("/preview-download", body)).json()
            self.assertTrue(review["complete"])
            self.assertEqual(review["total"], review["remaining"])
            stale = {**body, "proof": review["proof"], "source": "ms"}
            self.assertEqual((await post("/download", stale)).status_code, 409)
            self.assertEqual((await post("/preview-download", {**body, "folder": 0})).status_code, 422)
            state = (await self.client.get(route + "/download", headers=auth)).json()
            self.assertEqual(state, {"status": "idle"})

    async def test_device_monitor_is_private_cached_and_optional(self):
        spec = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["device_monitor"]
        route = "/api/v1" + spec["path"]
        self.assertEqual((await self.client.get(route)).status_code, 403)
        auth = await self.session()
        with patch("lp_service.devices.load_nvml", return_value=None) as driver, patch(
            "lp_service.devices.memory", return_value=None
        ) as memory:
            for _ in range(2):
                response = await self.client.get(route, headers=auth)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.json(), spec["unavailable"])
            driver.assert_called_once()
            memory.assert_called_once()

    async def test_workflow_folder_selects_only_the_bound_library_file(self):
        spec = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["workflow_folder"]
        url = "/api/v1" + spec["path"]
        auth = await self.session()
        home = self.app.state.roots.home
        flow = {"format": 1, "name": "demo", "id": "same", "revision": 1,
                "nodes": [], "edges": [], "target": ""}
        async def save(name):
            result = await self.client.post("/api/v1/library/save", headers=auth,
                                            json={"kind": "workflow", "name": name, "payload": flow})
            self.assertEqual(result.status_code, 200, result.text)
            return result.json()["id"]
        other = await save("原始配置")
        key = await save("独立 & 副本, 训练")
        request = {**spec["request"], "id": key}
        path = home / "workflows" / "独立 & 副本, 训练.lpflow.json"
        self.assertTrue(path.is_file())
        with (patch("lp_service.workflow_shell.available", return_value=True),
              patch("lp_service.workflow_shell.reveal") as native):
            self.assertTrue((await self.client.get("/api/v1/capabilities")).json()["workflow_folder"])
            self.assertEqual((await self.client.get(url)).status_code, 404)
            self.assertEqual((await self.client.post(url, json={})).status_code, 403)
            for suffix, body in [("", {"path": str(home.parent)}), ("?path=other", request),
                                 ("", {"id": "x"}), ("", {}), ("", {**request, "path": str(path)})]:
                reply = await self.client.post(url + suffix, json=body, headers=auth)
                self.assertEqual(reply.status_code, 422)
            native.assert_not_called()
            self.assertEqual((await self.client.post(url, json=spec["request"], headers=auth)).status_code, 404)
            reply = await self.client.post(url, json=request, headers=auth)
            self.assertEqual(reply.json(), spec["response"])
            native.assert_called_once_with(path)
            dest = home / "workflows" / "用户 文件夹" / path.name
            dest.parent.mkdir()
            path.rename(dest)
            self.assertEqual((await self.client.post(url, json=request, headers=auth)).status_code, 200)
            native.assert_called_with(dest)
            self.assertNotEqual(other, key)
            native.side_effect = OSError("no explorer")
            self.assertEqual((await self.client.post(url, json=request, headers=auth)).status_code, 409)
            dest.unlink()
            self.assertEqual((await self.client.post(url, json=request, headers=auth)).status_code, 404)
        with patch("lp_service.workflow_shell.available", return_value=False):
            self.assertFalse((await self.client.get("/api/v1/capabilities")).json()["workflow_folder"])
            self.assertEqual((await self.client.post(url, json=request, headers=auth)).status_code, 403)

    async def test_workflow_storage_requires_picker_and_moves_the_watched_tree(self):
        spec = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["workflow_storage"]
        base = "/api/v1"
        auth = await self.session()
        roots = self.app.state.roots
        home = roots.home
        dest = home / "我的工作流 & 2"
        dest.mkdir()

        async def post(route, body):
            return await self.client.post(base + spec[route], json=body, headers=auth)

        flow = {"format": 1, "name": "示例", "id": "same", "revision": 1, "nodes": [], "edges": [], "target": ""}
        row = (await self.client.post(base + "/library/save", headers=auth,
                                     json={"kind": "workflow", "name": "示例", "payload": flow})).json()
        self.assertEqual((await post("pick", {})).status_code, 403)
        self.assertEqual((await post("change", {"path": str(dest)})).status_code, 422)
        self.assertEqual((await self.client.post(base + spec["change"], json=spec["default"])).status_code, 403)
        original = (await self.client.get(base + spec["status"])).json()
        self.assertEqual(original["count"], 1)
        self.assertTrue(original["available"])
        self.assertEqual(Path(original["directory"]), home / "workflows")
        with patch.object(roots, "choose", side_effect=["", str(dest)]):
            self.assertIsNone((await post("pick", {})).json()["token"])
            choice = (await post("pick", {})).json()
        self.assertEqual(Path(choice["directory"]), dest)
        self.assertEqual(list(dest.iterdir()), [])
        req = {"generation": original["generation"], "token": choice["token"]}
        switched = (await post("change", req)).json()
        self.assertEqual(switched["moved"], 1)
        self.assertTrue((dest / row["info"]["file"]).is_file())
        self.assertFalse((home / "workflows" / row["info"]["file"]).exists())
        self.assertEqual((await post("change", req)).status_code, 409)
        self.assertEqual((await post("change", spec["default"])).status_code, 409)
        with (patch("lp_service.workflow_shell.available", return_value=True),
              patch("lp_service.workflow_shell.reveal") as reveal):
            opened = await self.client.post(base + "/library/open-folder", headers=auth, json={"id": row["id"]})
            self.assertEqual(opened.status_code, 200)
            reveal.assert_called_once_with(dest / row["info"]["file"])
        restored = (await post("change", {**spec["default"], "generation": switched["generation"]})).json()
        self.assertEqual(restored["directory"], original["directory"])
        self.assertEqual(restored["count"], 1)
        self.assertTrue((home / "workflows" / row["info"]["file"]).is_file())
        self.assertNotIn(str(dest), roots.path.read_text(encoding="utf-8"))

    async def test_draft_files_are_bounded_and_separate_from_named_workflows(self):
        url = "/api/v1/workflow-drafts"
        self.assertEqual((await self.client.get(url)).status_code, 403)
        auth = await self.session()
        flow = {"format": 1, "name": "同一名称", "id": "same", "revision": 1,
                "nodes": [], "edges": [], "target": ""}
        body = {"flow": flow, "key": "f" * 32}
        self.assertEqual((await self.client.post(url, json=body)).status_code, 403)
        for wrong in ({"key": "../workflows"}, {"key": None}, {"flow": {}}):
            self.assertEqual((await self.client.post(url, json={**body, **wrong}, headers=auth)).status_code, 422)
        for n in range(10):
            request = {"key": f"{n:032x}", "flow": {**flow, "revision": n + 1}}
            response = await self.client.post(url, json=request, headers=auth)
            self.assertEqual(response.status_code, 200, response.text)
        entries = (await self.client.get(url)).json()["items"]
        self.assertEqual(len(entries), 8)
        latest = f"{9:032x}"
        self.assertEqual((await self.client.get(url + "/" + latest)).json()["revision"], 10)
        root = self.app.state.roots.home
        self.assertEqual(len(list((root / "drafts").glob("*.lpflow.json"))), 8)
        self.assertEqual((await self.client.get("/api/v1/library?kind=workflow")).json()["total"], 0)
        self.assertFalse(list((root / "workflows").rglob("*.lpflow.json")))

    async def test_monitor_is_read_only_authenticated_and_uncached(self):
        url = "/api/v1/monitor"
        self.assertEqual((await self.client.get(url)).status_code, 403)
        auth = await self.session()
        self.assertIn("monitor", (await self.client.get("/api/v1/capabilities")).json()["features"])
        response = await self.client.get(url, headers=auth)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json(), {
            "active": 0, "queued": 0, "paused": False, "closing": False, "run": None
        })
        self.assertEqual((await self.client.post(url, json={}, headers=auth)).status_code, 405)
        self.assertEqual((await self.client.get(url + "?counts=bogus")).status_code, 422)
        self.assertNotIn("run", (await self.client.get(url + "?counts=true")).json())

    async def test_library_operations_use_session_and_existing_grants_only(self):
        base = "/api/v1/library"
        self.assertEqual((await self.client.get(base + "?kind=model")).status_code, 403)
        headers = await self.session()
        folder = self.app.state.roots.home / "images"
        folder.mkdir()
        request = {"field": "data.directory", "path": str(folder)}
        self.assertEqual((await self.client.post(base + "/reference", json=request)).status_code, 403)

        async def post(path, body):
            return await self.client.post(base + path, json=body, headers=headers)

        self.assertEqual((await post("/reference", request)).status_code, 422)
        expected = self.app.state.roots.add("data", folder)
        self.assertEqual((await post("/reference", request)).json(), {"ref": expected})
        body = {"kind": "dataset", "name": "训练图", "payload": {"data.directory": expected}}
        result = await post("/save", body)
        self.assertEqual(result.status_code, 200, result.text)
        row = result.json()
        self.assertEqual((await post("/save", body)).status_code, 409)
        self.assertEqual((await self.client.get(base + "?kind=dataset")).json()["items"], [row])
        page = base + "/" + row["id"]
        self.assertEqual((await self.client.get(page)).json()["payload"], body["payload"])
        self.assertIsNone((await self.client.get(page)).json()["accessed"])
        self.assertEqual((await self.client.post(base + "/visit", json=row)).status_code, 403)
        at = (await post("/visit", row)).json()["accessed"]
        self.assertGreater(at, 0)
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())
        results = (await self.client.get(base, params=contract["library_sort"]["query"])).json()
        self.assertEqual(results["limit"], contract["library_sort"]["limit"])
        self.assertEqual(results["offset"], 0)
        (folder / "训练图.csv").touch()
        (folder / "训练图.txt").touch()
        (folder / "另一张图.csv").touch()
        browse = {"ref": expected, **contract["browse_filter"]["query"]}
        files = (await self.client.get("/api/v1/resources/browse", params=browse)).json()
        self.assertEqual([item["name"] for item in files["entries"]], ["训练图.csv"])
        self.assertEqual(results["items"], [{**row, "accessed": at}])
        self.assertEqual((await self.client.get(base + "?kind=dataset&sort=bad")).status_code, 422)
        self.assertEqual((await post("/remove", {**row, "revision": 2})).status_code, 409)
        self.assertEqual((await post("/remove", row)).status_code, 200)
        self.assertEqual((await self.client.get(page)).status_code, 404)
        self.assertTrue(folder.is_dir())

    async def test_untrusted_path_and_malformed_toml(self):
        auth = await self.session()
        for doc in [
            "",
            "xxx",
            "schema_version=1\n[model]\nroot='.'",
            "schema_version=1\n[model]\nroot='D:/other'",
            "schema_version=1\nunknown=1",
        ]:
            result = await self.client.post("/api/v1/workflows/import", headers=auth, json={"native": doc})
            self.assertEqual(result.status_code, 422)
        for ref in ("", "../output", "@missing"):
            self.assertEqual(
                (await self.client.get("/api/v1/resources/browse", params={"ref": ref})).status_code, 422
            )

    async def test_background_operation_appears_in_both_exit_views_and_needs_explicit_review(self):
        from unittest.mock import PropertyMock
        from lp_service.store import Store

        auth = await self.session()
        self.app.state.request_shutdown = self.fail
        operation = dict(id="a" * 32, name="创建量化副本")
        with patch.object(Store, "exit_operation", new_callable=PropertyMock, return_value=operation):
            for path in ("monitor?counts=true", "runs?active=true"):
                view = (await self.client.get("/api/v1/" + path, headers=auth)).json()
                self.assertEqual(view["operation"], operation)
                self.assertEqual(view["active"], 0)
            body = dict(confirm=True, ids=[], queued=0)
            for extra in ({}, dict(operation_id="b" * 32)):
                response = await self.client.post("/api/v1/service/shutdown", headers=auth, json={**body, **extra})
                self.assertEqual(response.status_code, 409, response.text)
            with patch("lp_service.runs._wait_for_finish"):
                response = await self.client.post("/api/v1/service/shutdown", headers=auth,
                                                  json=dict(body, operation_id=operation["id"]))
                self.assertEqual(response.status_code, 202, response.text)

    async def test_shutdown_checks_the_reviewed_queue_count_and_invalid_requests_leave_service_open(self):
        self.app.state.request_shutdown = self.fail
        auth = await self.session()
        reviewed = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())["shutdown"]
        for body, status in ((reviewed, 409), ({**reviewed, "ids": []}, 409),
                             ({**reviewed, "ids": [], "queued": False}, 422),
                             ({**reviewed, "ids": [], "queued": None}, 422)):
            result = await self.client.post("/api/v1/service/shutdown", headers=auth, json=body)
            self.assertEqual(result.status_code, status, result.text)
        self.assertFalse((await self.client.get("/api/v1/capabilities", headers=auth)).json()["closing"])

    async def test_malformed_json_and_cross_origin_control_never_start_a_run(self):
        headers = {**await self.session(), "content-type": "application/json"}
        for raw in (b"[NaN]", b"{", b'{"flow":{"x":1e700}}'):
            r = await self.client.post("/api/v1/checks", headers=headers, content=raw)
            self.assertEqual(r.status_code, 422)
            self.assertIn("message", r.json()["error"])
        for route in ("queue", "service/shutdown", "runs/demo/control", "runs"):
            r = await self.client.post(
                "/api/v1/" + route, headers={"Origin": "http://127.0.0.1:123"}, json={}
            )
            self.assertEqual(r.status_code, 403)
        r = await self.client.get("/api/v1/runs", headers=headers)
        self.assertEqual(r.json()["total"], 0)

    async def test_occupied_port_does_not_open_or_schedule(self):
        from lp_service.options import serve
        from lp_trainer.cli import parser

        with socket.socket() as other, tempfile.TemporaryDirectory() as root:
            other.bind(("127.0.0.1", 0))
            other.listen(1)
            args = parser().parse_args(
                ["serve", "--open", "--home", root, "--port", str(other.getsockname()[1])]
            )
            with patch("lp_service.api.create_app") as create, self.assertRaisesRegex(ValueError, "端口"):
                serve(args)
            create.assert_not_called()
            self.assertFalse((Path(root) / "resources.json").exists())

    async def test_diagnostics_excludes_paths_and_never_probes_cuda(self):
        await self.session()
        with patch("lp_trainer.doctor._cuda", side_effect=AssertionError("GPU")):
            r = await self.client.get("/api/v1/diagnostics")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("torch", data["dependencies"])
        self.assertIn("uvicorn", data["service"])
        for key in ("executable", "home", "gpu", "resources", "token"):
            self.assertNotIn(key, data)
        runs = (await self.client.get("/api/v1/runs")).json()
        self.assertEqual(runs["active"], 0)
