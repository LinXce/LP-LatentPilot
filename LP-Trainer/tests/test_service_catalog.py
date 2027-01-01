import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lp_service.catalog import NODES, snapshot
from lp_service.modules import MODULES
from lp_service.resources import Roots
from lp_trainer.config import schema


class ServiceCatalog(unittest.TestCase):
    def test_eight_contracts_cover_native_schema_and_ports(self):
        snap = snapshot()
        self.assertEqual((len(snap["catalogs"]), len(NODES)), (8, 48))
        self.assertEqual(len(NODES["train"]["inputs"]), 13)
        self.assertEqual(len(MODULES), 27)
        for kind, module in MODULES.items():
            inputs = {p["id"]: p for p in NODES[module.host]["inputs"]}
            self.assertTrue(inputs[kind]["module"])
            self.assertFalse(inputs[kind]["required"])
            self.assertFalse(inputs[kind]["many"])
            self.assertEqual(NODES[kind]["module"]["fields"], module.fields)
        for key in ("runtime.lora_forward", "runtime.lora_backward", "runtime.int8_gemm",
                    "runtime.ffn_chunk_rows", "runtime.ffn_gate_cache", "runtime.attention_backend"):
            self.assertIn(key, MODULES["precision"].fields)
            self.assertIn(key, MODULES["kernels"].fields)
            self.assertEqual([s.host for s in MODULES.values() if key in s.fields].count("kernels"), 1)
        outputs = {p["id"] for n in NODES.values() for p in n["outputs"]}
        for spec in NODES.values():
            for pin in spec["inputs"]:
                self.assertLessEqual(set(pin["types"]), outputs)
        for key, cat in snap["catalogs"].items():
            fields = schema(*key.split("/"))["fields"]
            self.assertEqual(cat["fields"].keys(), fields.keys())
            for name, meta in cat["fields"].items():
                self.assertIn(meta["owner"], set(NODES) | {"protocol"})
                self.assertEqual({k: v for k, v in meta.items() if k != "owner"}, fields[name])

    def test_static_service_contract_is_light(self):
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys;from lp_service.catalog import snapshot;snapshot();"
            "assert not ({'torch','uvicorn','fastapi','diffusers'} & sys.modules.keys())",
        ]
        subprocess.run(cmd, check=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_resources_stay_bound_and_missing_is_not_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            folder = base / "图片"
            folder.mkdir()
            roots = Roots(base / "home")
            ref = roots.add("data", folder)
            self.assertEqual(roots.reference(folder, ["data"]), ref)
            for name in ("", ".", "x/..", ref + "/../home", ref + "/D:/test", ref + "//windows"):
                with self.assertRaises(ValueError):
                    roots.resolve(name, ["data"])
            with self.assertRaises(ValueError):
                roots.resolve(ref, ["models"])
            folder.rename(base / "changed")
            with self.assertRaises(ValueError):
                roots.resolve(ref, ["data"])
            self.assertFalse(roots.describe()[-1]["available"])
            self.assertNotIn(str(folder), json.dumps(snapshot(), ensure_ascii=False))
