"""Run inside the lightweight MCP environment. Connect a real client to an isolated workspace."""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError:
    raise unittest.SkipTest("optional MCP environment") from None

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "serve_mcp.py"


PYTHON = SCRIPT.parents[1] / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


@unittest.skipUnless(PYTHON.is_file(), "MCP checkout needs a separate engine venv")
class AgentProtocolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.home = Path(tmp).resolve() / "本机 Agent"
        self.engine(
            "-c",
            "from pathlib import Path;import sys;from lp_service.resources import Roots;"
            "from lp_service.library import Library;from lp_service.store import Store;"
            "r=Roots(Path(sys.argv[1]));Library(Store(r.home),r)",
            str(self.home),
        )

    def engine(self, *args, payload=None):
        result = subprocess.run(
            [str(PYTHON), "-I", "-B", "-X", "utf8", *args],
            capture_output=True,
            encoding="utf-8",
            timeout=30,
            check=True,
            input=json.dumps(payload),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.stdout:
            return json.loads(result.stdout)

    def cli(self, action, request, *extra):
        return self.engine(
            "-m",
            "lp_trainer",
            "agent",
            action,
            "--home",
            str(self.home),
            "--input",
            "-",
            *extra,
            payload=request,
        )

    @asynccontextmanager
    async def connect(self, *args):
        opts = StdioServerParameters(
            command=sys.executable,
            args=["-I", "-B", "-X", "utf8", str(SCRIPT), "--home", str(self.home), *args],
        )
        async with stdio_client(opts) as (read, write), ClientSession(read, write) as session:
            server = await session.initialize()
            self.assertEqual(server.serverInfo.name, "LP-LatentPilot")
            yield session

    async def test_stdio_default_readonly(self):
        async with self.connect() as session:
            tools = (await session.list_tools()).tools
            self.assertNotIn("lp_apply", {t.name for t in tools})
            self.assertTrue(all(t.annotations.readOnlyHint for t in tools))
            about = await session.call_tool("lp_about", {})
            self.assertFalse(about.structuredContent["can_apply"])
            result = await session.call_tool("lp_list", {"query": {"kind": "workflow"}})
            self.assertEqual(result.structuredContent["total"], 0)
            plan = await session.call_tool("lp_plan", {"change": {"name": "只读预览", "kind": "workflow"}})
            self.assertTrue(plan.structuredContent["digest"])
            self.assertEqual((await asyncio.to_thread(self.cli, "list", {"kind": "workflow"}))["total"], 0)

    async def test_stdio_writes_and_conflicts(self):
        async with self.connect("--allow-write") as session:
            tools = (await session.list_tools()).tools
            self.assertEqual([t.name for t in tools if not t.annotations.readOnlyHint], ["lp_apply"])
            change = {
                "kind": "workflow",
                "name": "测试 MCP",
                "nodes": {"train": {"params": {"training.max_steps": 51}}},
            }
            plan = await session.call_tool("lp_plan", {"change": change})
            self.assertFalse(plan.isError, plan.content)
            token = plan.structuredContent["digest"]
            bad = await session.call_tool("lp_apply", {"change": change, "digest": "bad"})
            self.assertTrue(bad.isError)
            saved = await session.call_tool("lp_apply", {"change": change, "digest": token})
            self.assertFalse(saved.isError, saved.content)
            row = saved.structuredContent["saved"]
            query = {"id": row["id"]}
            view = await session.call_tool("lp_get", {"query": query})
            self.assertEqual(
                view.structuredContent["payload"],
                (await asyncio.to_thread(self.cli, "get", query))["payload"],
            )
            edit = {**query, "kind": "workflow", "revision": 1, "name": "新名称"}
            plan = await session.call_tool("lp_plan", {"change": edit})
            other = {**edit, "name": "画布编辑"}
            alternate = await asyncio.to_thread(self.cli, "plan", other)
            await asyncio.to_thread(self.cli, "apply", other, "--digest", alternate["digest"])
            stale = await session.call_tool(
                "lp_apply", {"change": edit, "digest": plan.structuredContent["digest"]}
            )
            self.assertTrue(stale.isError)
            self.assertEqual((await asyncio.to_thread(self.cli, "get", query))["name"], "画布编辑")
