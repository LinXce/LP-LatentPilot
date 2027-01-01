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
