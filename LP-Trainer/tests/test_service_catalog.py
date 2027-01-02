import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lp_service.catalog import NODES, snapshot
from lp_service.modules import MODULES
from lp_service.resources import Roots, authorized
from lp_trainer.config import schema


class ServiceCatalog(unittest.TestCase):
    def test_adapter_contracts_cover_native_schema_and_ports(self):
        snap = snapshot()
        self.assertEqual((len(snap["catalogs"]), len(NODES)), (16, 57))
        self.assertIn("training_stages", snap["capabilities"]["features"])
        for feature in ("data_stages", "data_stage_epochs", "auto_captions", "dataset_choices"):
            self.assertIn(feature, snap["capabilities"]["features"])
        self.assertEqual(NODES["data_stage"]["fields"], ["data.end_step", "data.end_epoch"])
        self.assertTrue(NODES["data_schedule"]["inputs"][0]["many"])
        for kind in ("train", "statistics", "preview"):
            pin = next(p for p in NODES[kind]["inputs"] if p["id"] == "data")
            self.assertEqual(set(pin["types"]), {"data", "scheduled_data"})
        self.assertIn("slider_lora", snap["capabilities"]["features"])
        self.assertEqual(NODES["slider"]["outputs"][0]["id"], "subset")
        for feature in ("output_sink", "training_sinks", "prompt_sizes", "device_monitor"):
            self.assertIn(feature, snap["capabilities"]["features"])
        train, output = NODES["train"], NODES["output"]
        self.assertEqual(len(train["inputs"]), 11)
        self.assertEqual([p["id"] for p in train["inputs"] if p["required"]], ["adapted", "data"])
        self.assertEqual([p["id"] for p in train["outputs"] if p["required"]], ["output"])
        self.assertFalse(train["outputs"][0]["many"])
        self.assertEqual([p["label"] for p in train["outputs"]],
                         ["保存", "检查点", "采样", "指标", "样图", "产物"])
        for kind in ("output", "checkpoint", "sample"):
            self.assertNotIn(kind, [p["id"] for p in train["inputs"]])
            self.assertFalse(next(p for p in train["outputs"] if p["id"] == kind)["many"])
            self.assertEqual(NODES[kind]["outputs"], [])
            self.assertEqual(NODES[kind]["inputs"][0]["id"], kind)
            self.assertTrue(NODES[kind]["inputs"][0]["many"])
        self.assertIn("training_controls", snap["capabilities"]["features"])
        self.assertEqual(output["outputs"], [])
        self.assertEqual(output["inputs"][0]["id"], "output")
        self.assertTrue(output["inputs"][0]["many"])
        self.assertEqual(len(MODULES), 31)
        for kind, module in MODULES.items():
            inputs = {p["id"]: p for p in NODES[module.host]["inputs"]}
            self.assertTrue(inputs[kind]["module"])
            self.assertEqual(inputs[kind]["required"], kind == "prompts")
            self.assertFalse(inputs[kind]["many"])
            self.assertEqual(NODES[kind]["module"]["fields"], module.fields)
        for key in ("runtime.lora_forward", "runtime.lora_backward", "runtime.int8_gemm", "runtime.moss_int8_split",
                    "runtime.lokr_mix", "runtime.lokr_projection", "runtime.norm_rope",
                    "runtime.int8_decode", "runtime.convrot", "runtime.fp8_decode",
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
            # Endpoints only exist inside data.stages in the native config.
            controls = {"data.end_step", "data.end_epoch"}
            self.assertEqual(cat["fields"].keys(), fields.keys() | controls)
            epoch = cat["fields"]["data.end_epoch"]
            self.assertEqual((epoch["owner"], epoch["minimum"], epoch["default"]), ("data_stage", 1, 1))
            self.assertNotIn("data.end_step", fields)
            end = cat["fields"]["data.end_step"]
            self.assertEqual((end["owner"], end["default"]), ("data_stage", 1000))
            for name, meta in cat["fields"].items():
                self.assertIn(meta["owner"], set(NODES) | {"protocol"})
                if name not in controls:
                    self.assertEqual({k: v for k, v in meta.items() if k != "owner"}, fields[name])

    def test_static_service_contract_is_light(self):
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys;from lp_service.catalog import snapshot;snapshot();"
            "from lp_service.agent import routing;"
            "from lp_service import native, tuning_worker, trial_worker;"
            "unexpected = {'torch', 'uvicorn', 'fastapi', 'diffusers', 'lp_service.compiler', "
            "'lp_service.inspection', 'lp_trainer.validation'} & sys.modules.keys();"
            "assert not unexpected, sorted(unexpected)",
        ]
        subprocess.run(cmd, check=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_model_search_only_sees_available_model_and_cache_grants(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            home = base / "home"
            roots = Roots(home)
            for role in ("data", "models", "imports", "cache", "restore"):
                folder = base / role
                folder.mkdir()
                roots.add(role, folder)
            self.assertEqual(authorized(roots), [home / "cache", base / "models", base / "cache"])
            (base / "models").rename(base / "moved")
            self.assertEqual(authorized(roots), [home / "cache", base / "cache"])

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
