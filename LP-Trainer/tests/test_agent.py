"""End-to-end edits using the same service library as a live Canvas process."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service.agent.contract import REQUESTS
    from lp_service.agent.gateway import call
    from lp_service.compiler import compile_branch
    from lp_service.errors import Problem
    from lp_service.library import Library
    from lp_service.resources import Roots
    from lp_service.store import Store
except ImportError:
    raise unittest.SkipTest("lp-trainer[service] only") from None


def ref(record):
    return {k: record[k] for k in ("id", "revision")}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.home = self.folder / "服务"
        self.model, self.data = self.folder / "模型", self.folder / "图像"
        self.model.mkdir()
        self.data.mkdir()
        self.roots = Roots(self.home)
        self.m = self.roots.add("models", self.model)
        self.d = self.roots.add("data", self.data)
        self.out = self.roots.reference(self.home / "output", ("output",))
        self.library = Library(Store(self.home), self.roots)
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.model_change = {
            "kind": "model",
            "name": "模型 A",
            "params": {"components.base_model": "anima", "model.root": str(self.model)},
        }
        self.data_change = {"kind": "dataset", "name": "图文对", "params": {"data.directory": self.d}}

    def invoke(self, action, args=None, digest=None):
        return call(self.home, action, REQUESTS[action].model_validate(args or {}), digest=digest)

    def save(self, args):
        token = self.invoke("plan", args)["digest"]
        return self.invoke("apply", args, token)["saved"]

    def test_new_output_prefers_one_file_without_changing_ema_training(self):
        row = self.save({"kind": "workflow", "name": "EMA",
                         "nodes": {"train": {"params": {"training.ema_window": 0.1}}}})
        for index, expected in enumerate((False, True, False)):
            if index:  # Check the starter before making any output edits.
                row = self.save({"kind": "workflow", **ref(row),
                                 "nodes": {"output": {"params": {"output.export_ema": expected}}}})
            nodes = {n["id"]: n["params"] for n in self.library.read(row["id"])["payload"]["nodes"]}
            self.assertIs(nodes["output"]["output.export_ema"], expected)
            self.assertEqual(nodes["train"]["training.ema_window"], 0.1)

    def test_pair_binding_is_atomic_and_cannot_become_a_flat_preset(self):
        entries = []
        for name in ("minus", "plus"):
            (self.data / name).mkdir()
            (self.data / name / "1.png").touch()
            entries.append({"name": name, "params": {"data.directory": self.d + "/" + name,
                                                      "data.recursive": True}})
        pair = self.save({"kind": "dataset", "name": "pair",
                          "collection": {"paired": True, "entries": entries, "caption": "sky"}})
        self.assertEqual(self.invoke("check", ref(pair))["pairs"], 1)
        with self.assertRaisesRegex(Problem, "配对图片"):
            self.save({"kind": "workflow", "name": "wrong", "nodes": {"subset": {"use": ref(pair)}}})
        change = {"kind": "workflow", "name": "slider", "remove_nodes": ["subset"],
                  "nodes": {"slider": {"kind": "slider", "use": ref(pair), "x": 0, "y": 200}},
                  "connect": [{"source": "slider", "target": "dataset", "port": "subset"}]}
        row = self.save(change)
        nodes = self.library.read(row["id"])["payload"]["nodes"]
        params = next(n["params"] for n in nodes if n["kind"] == "slider")
        self.assertEqual(params["data.slider_negative_dir"], self.d + "/minus")
        self.assertEqual(params["data.slider_positive_dir"], self.d + "/plus")
        self.assertEqual(params["data.slider_target"], "sky")

    def test_slider_can_switch_sources_without_discarding_directory_or_text_drafts(self):
        change = {"kind": "workflow", "name": "slider", "remove_nodes": ["subset"],
                  "nodes": {"slider": {"kind": "slider", "x": 0, "y": 200}},
                  "connect": [{"source": "slider", "target": "dataset", "port": "subset"}]}
        missing = self.invoke("plan", change)["info"]["unbound"]["train"]
        self.assertIn(["slider", "data.slider_negative_dir"], missing)
        self.assertIn(["slider", "data.slider_positive_dir"], missing)
        row = self.save(change)

        def edit(params):
            nonlocal row
            row = self.save({"kind": "workflow", **ref(row), "nodes": {"slider": {"params": params}}})
            return next(n for n in self.library.read(row["id"])["payload"]["nodes"] if n["kind"] == "slider")

        text = {"data.slider_mode": "text", "data.slider_target": "sky",
                "data.slider_negative": "grey sky", "data.slider_positive": "blue sky"}
        self.assertEqual(edit(text)["params"], text)
        pair = {"data.slider_mode": "paired", "data.slider_negative_dir": self.d}
        self.assertEqual(edit(pair)["params"], {**pair, "data.slider_target": "sky"})
        restored = edit({"data.slider_mode": "text"})
        self.assertEqual(restored["params"], text)
        self.assertEqual(restored["inactive"]["data.slider_negative_dir"], self.d)
        with self.assertRaisesRegex(ValueError, "切换 Slider"):
            edit({"data.slider_positive_dir": self.d})

    def test_duration_changes_keep_one_goal_and_round_trip_old_draft(self):
        steps, epochs = "training.max_steps", "training.max_epochs"

        def edit(row, params):
            saved = self.save({"kind": "workflow", **ref(row), "nodes": {"train": {"params": params}}})
            nodes = self.library.read(saved["id"])["payload"]["nodes"]
            return saved, next(n for n in nodes if n["kind"] == "train")

        row = self.save({"kind": "workflow", "name": "目标", "nodes": {"train": {"params": {steps: 73}}}})
        first, node = edit(row, {epochs: 50})
        self.assertEqual(node["params"][epochs], 50)
        self.assertNotIn(steps, node["params"])
        self.assertEqual(node["inactive"][steps], 73)
        second, node = edit(first, {epochs: 0})
        self.assertEqual(node["params"][steps], 73)
        self.assertNotIn(epochs, node["params"])
        with self.assertRaisesRegex(ValueError, "只能选择"):
            edit(second, {steps: 35, epochs: 18})
        third, _ = edit(second, {epochs: 9})
        _, node = edit(third, {steps: 14})
        self.assertEqual(node["params"][steps], 14)
        self.assertNotIn(epochs, node["params"])
        self.assertEqual(node["inactive"][epochs], 9)

    def test_shared_duration_masks_the_hosts_saved_value_until_disconnected(self):
        steps, epochs = "training.max_steps", "training.max_epochs"
        row = self.save({"kind": "workflow", "name": "共享训练总量",
                         "nodes": {"train": {"params": {steps: 73}}}})
        link = {"source": "duration", "target": "train", "port": "value"}
        row = self.save({
            "kind": "workflow", **ref(row),
            "nodes": {"duration": {"kind": "value", "x": 0, "y": 500, "params": {steps: 24}}},
            "connect": [link],
        })
        row = self.save({"kind": "workflow", **ref(row), "nodes": {"train": {"params": {epochs: 5}}}})
        self.assertEqual(self.invoke("check", ref(row))["scope"], "graph")
        nodes = {n["id"]: n for n in self.library.read(row["id"])["payload"]["nodes"]}
        self.assertEqual(nodes["duration"]["params"], {epochs: 5})
        self.assertEqual(nodes["duration"]["inactive"][steps], 24)
        self.assertEqual(nodes["train"]["params"], {steps: 73})
        with self.assertRaisesRegex(Problem, "只能连接一个"):
            self.invoke("plan", {
                "kind": "workflow", **ref(row),
                "nodes": {"second": {"kind": "value", "x": 0, "y": 700, "params": {steps: 17}}},
                "connect": [{**link, "source": "second"}],
            })
        row = self.save({"kind": "workflow", **ref(row), "disconnect": [link]})
        nodes = {n["id"]: n for n in self.library.read(row["id"])["payload"]["nodes"]}
        self.assertEqual(nodes["train"]["params"], {steps: 73})

    def test_preview_cannot_write_grant_directories_or_change_access_time(self):
        resources = (self.home / "resources.json").read_bytes()
        self.invoke("plan", self.model_change)
        self.assertEqual(self.library.listing("model")["total"], 0)
        self.assertFalse((self.home / "agent-history").exists())
        for value in (str(self.folder), self.d, self.m + "/../图像", "@unknown", "."):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.invoke(
                    "plan",
                    {**self.model_change, "params": {"components.base_model": "anima", "model.root": value}},
                )
        self.assertEqual(resources, (self.home / "resources.json").read_bytes())
        row = self.save(self.model_change)
        item = self.invoke("get", {"id": row["id"]})
        self.assertIsNone(item["accessed"])
        self.assertEqual(item["payload"]["model.root"], self.m)
        self.assertNotIn(str(self.home), str(self.invoke("roots")))
        self.assertTrue(self.invoke("check", ref(row))["missing"])
        self.assertEqual(self.invoke("list", {"kind": "model", "q": "anima"})["total"], 1)
        self.assertEqual(self.invoke("check", {**ref(row), "full": True})["state"], "blocked")
        with self.assertRaises(Problem):
            self.invoke("browse", {"ref": self.out})

    def test_preset_switch_drops_old_parts_and_rejects_duplicate_at_preview(self):
        (self.model / "anima.safetensors").touch()
        item = self.save(
            {
                **self.model_change,
                "params": {**self.model_change["params"], "model.transformer": self.m + "/anima.safetensors"},
            }
        )
        change = {"kind": "model", **ref(item), "params": {"components.base_model": "krea2"}}
        with self.assertRaisesRegex(Problem, "新底模路径"):
            self.invoke("plan", change)
        with self.assertRaisesRegex(Problem, "同名"):
            self.invoke("plan", {**self.model_change, "name": "模型 ａ"})
        change["params"]["model.root"] = self.m
        updated = self.save(change)
        self.assertEqual(self.library.read(updated["id"])["payload"], change["params"])

    def test_wrong_or_stale_preview_never_overwrites_the_other_editor(self):
        row = self.save(self.data_change)
        edit = {"kind": "dataset", **ref(row), "params": {"data.repeats": 4}}
        preview = self.invoke("plan", edit)
        self.assertEqual(preview["changes"][0]["path"], "/payload/data.repeats")
        with self.assertRaises(Problem):
            self.invoke("apply", edit)
        with self.assertRaises(Problem):
            self.invoke("apply", {**edit, "name": "替换"}, preview["digest"])
        other = self.library.save(
            {
                **ref(row),
                "name": "窗口",
                "kind": "dataset",
                "payload": {"data.directory": self.d, "data.repeats": 8},
            }
        )
        with self.assertRaisesRegex(Problem, "已更新"):
            self.invoke("apply", edit, preview["digest"])
        self.assertEqual(self.library.read(other["id"])["payload"]["data.repeats"], 8)
        with self.assertRaisesRegex(Problem, "同名"):
            self.save({**self.data_change, "name": "窗口"})
        self.assertFalse((self.home / "agent-history").exists())

    def test_group_edit_preserves_siblings_and_can_restore(self):
        (self.data / "b").mkdir()
        collection = {
            "primary": 1,
            "note": "保留备注",
            "entries": [
                {"name": "A", "params": {"data.directory": self.d}},
                {"name": "B", "params": {"data.directory": self.d + "/b", "data.repeats": 2}},
            ],
        }
        row = self.save({"kind": "dataset", "name": "合集", "collection": collection})
        row = self.save({"kind": "dataset", **ref(row), "group": 0, "params": {"data.repeats": 6}})
        item = self.invoke("get", {"id": row["id"]})
        self.assertEqual(item["backups"], [1])
        self.assertEqual(item["collection"]["entries"][0]["params"]["data.repeats"], 6)
        self.assertEqual(item["payload"], collection["entries"][1]["params"])
        restored = self.save({"kind": "dataset", **ref(row), "restore_revision": 1})
        self.assertEqual(restored["revision"], 3)
        self.assertEqual(self.library.read(row["id"])["collection"], collection)

    def test_original_flat_resource_can_be_restored_after_conversion_to_groups(self):
        first = self.save(self.data_change)
        group = {"entries": [{"name": "已分组", "params": self.data_change["params"]}]}
        grouped = self.save({"kind": "dataset", **ref(first), "collection": group})
        with self.assertRaises(Problem):
            self.library.save(
                {"kind": "dataset", **ref(grouped), "name": "旧画布", "payload": self.data_change["params"]}
            )
        restored = self.save({"kind": "dataset", **ref(grouped), "restore_revision": 1})
        self.assertNotIn("collection", self.library.read(restored["id"]))
        self.assertEqual(self.library.read(first["id"])["payload"], self.data_change["params"])

    def test_bound_workflow_matches_compiler_and_copy_is_independent(self):
        model, dataset = self.save(self.model_change), self.save(self.data_change)
        change = {
            "kind": "workflow",
            "name": "工作流",
            "nodes": {
                "model": {"use": ref(model)},
                "subset": {"use": ref(dataset)},
                "output": {"params": {"output.parent": self.out}},
                "dataset": {"params": {"data.resolution": 768}},
                "optimizer": {
                    "kind": "optimizer",
                    "x": 2,
                    "y": 550,
                    "params": {"training.learning_rate": 0.00005},
                },
                "train": {"params": {"training.batch_size": 2}},
            },
            "connect": [{"source": "optimizer", "target": "train", "port": "optimizer"}],
        }
        row = self.save(change)
        original = self.library.read(row["id"])["payload"]
        compiled = compile_branch(self.roots, original, "train")
        self.assertEqual(compiled.cfg["components"]["base_model"], "anima")
        self.assertTrue(compiled.cfg["model"]["offline"])
        self.assertEqual(compiled.cfg["training"]["batch_size"], 2)
        self.assertEqual(compiled.cfg["training"]["learning_rate"], 0.00005)
        self.assertEqual(compiled.cfg["data"]["resolution"], 768)
        self.assertEqual(self.invoke("check", ref(row))["unbound"], {})
        copy = self.save(
            {
                "kind": "workflow",
                **ref(row),
                "name": "另一个实验",
                "as_copy": True,
                "remove_nodes": ["optimizer"],
                "nodes": {"dataset": {"params": {"data.megapixels": 1.5}}},
            }
        )
        cloned = self.library.read(copy["id"])["payload"]
        self.assertNotEqual(original["id"], cloned["id"])
        self.assertTrue(all(e["source"] != "optimizer" for e in cloned["edges"]))
        node = next(n for n in cloned["nodes"] if n["id"] == "dataset")
        self.assertEqual(node["params"], {"data.megapixels": 1.5})
        self.assertEqual(node["inactive"], {"data.resolution": 768})
        self.assertEqual(self.library.read(row["id"])["payload"], original)
        self.assertEqual(self.library.listing("workflow")["total"], 2)

    def test_invalid_graph_and_bad_parameter_cannot_be_saved(self):
        change = {"kind": "workflow", "name": "未完成"}
        self.assertTrue(self.invoke("plan", change)["info"]["unbound"])
        for bad in [
            {"nodes": {"train": {"params": {"training.batch_size": 0}}}},
            {"nodes": {"train": {"params": {"training.batch_size": True}}}},
            {"nodes": {"model": {"params": {"training.max_steps": 4}}}},
            {"nodes": {"dataset": {"params": {"data.resolution": 512, "data.megapixels": 1}}}},
            {"nodes": {"missing": {"params": {}}}},
            {"connect": [{"source": "adapter", "target": "model", "port": "dit", "out": "adapted"}]},
            {"connect": [{"source": "train", "target": "train", "port": "metrics"}]},
            {"remove_nodes": ["model"]},
            {"target": "not-here"},
            {"revision": 1},
            {"params": {"model.root": "C:\\"}},
            {"kind": "dataset", "nodes": {"x": {}}},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.invoke("plan", {**change, **bad})
        self.assertEqual(self.library.listing("workflow")["total"], 0)
        with self.library.store.connection() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 0)

    def test_module_ownership_shared_values_and_switching_models(self):
        workflow = {
            "kind": "workflow",
            "name": "拆分的组件",
            "nodes": {
                "batch": {"kind": "batch", "x": 0, "y": 500},
                "batch_value": {"kind": "value", "x": 15, "y": 750, "params": {"training.batch_size": 1}},
                "dit": {"kind": "dit", "x": -300, "y": 0},
            },
            "connect": [
                {"source": "batch_value", "target": "batch", "port": "value"},
                {"source": "batch", "target": "train", "port": "batch"},
                {"source": "dit", "target": "model", "port": "dit"},
            ],
        }
        row = self.save(workflow)
        (self.model / "test.safetensors").touch()
        preset = self.save(
            {
                **self.model_change,
                "params": {**self.model_change["params"], "model.transformer": self.m + "/test.safetensors"},
            }
        )
        row = self.save(
            {
                "kind": "workflow",
                **ref(row),
                "nodes": {"model": {"use": ref(preset)}, "train": {"params": {"training.batch_size": 3}}},
            }
        )
        by_id = {n["id"]: n for n in self.library.read(row["id"])["payload"]["nodes"]}
        self.assertEqual(by_id["batch_value"]["params"]["training.batch_size"], 3)
        self.assertEqual(by_id["dit"]["params"]["model.transformer"], self.m + "/test.safetensors")
        self.assertNotIn("model.transformer", by_id["model"]["params"])
        self.assertNotIn("training.batch_size", by_id["train"]["params"])
        row = self.save(
            {
                "kind": "workflow",
                **ref(row),
                "nodes": {
                    "second": {"kind": "batch", "x": 120, "y": 50},
                    "model": {"params": {"components.base_model": "krea2"}},
                },
                "connect": [{"source": "batch_value", "target": "second", "port": "value"}],
            }
        )
        by_id = {n["id"]: n for n in self.library.read(row["id"])["payload"]["nodes"]}
        self.assertFalse(by_id["dit"]["params"])
        self.assertEqual(by_id["model"]["drafts"]["anima"]["model.root"], self.m)
        with self.assertRaisesRegex(Problem, "共享"):
            self.invoke(
                "plan",
                {"kind": "workflow", **ref(row), "nodes": {"train": {"params": {"training.batch_size": 6}}}},
            )
        updated = self.save(
            {"kind": "workflow", **ref(row), "nodes": {"batch_value": {"params": {"training.batch_size": 6}}}}
        )
        self.assertEqual(updated["revision"], 4)

    def test_expanded_canvas_runtime_keeps_compact_values_only_as_drafts(self):
        from lp_service.agent.workflow import validate_flow

        mode, memory = "runtime.compute_mode", "runtime.ram_cache_mib"
        row = self.save({
            "kind": "workflow", "name": "保留节点本地值",
            "nodes": {"runtime": {"kind": "runtime", "x": 0, "y": 500,
                                  "params": {mode: "deterministic", memory: 256}}},
            "connect": [{"source": "runtime", "target": "train", "port": "runtime"}],
        })
        row = self.save({
            "kind": "workflow", **ref(row),
            "nodes": {"precision": {"kind": "precision", "x": -300, "y": 500,
                                    "params": {mode: "fast_int8"}},
                      "cache": {"kind": "cache", "x": -300, "y": 700}},
            "connect": [{"source": k, "target": "runtime", "port": k} for k in ("precision", "cache")],
        })
        flow = self.library.read(row["id"])["payload"]
        _, submitted = validate_flow(self.roots, flow)
        active = {n["id"]: n["params"] for n in submitted["nodes"]}
        self.assertEqual(active["runtime"], {})
        self.assertEqual(active["precision"][mode], "fast_int8")
        self.assertEqual(active["cache"], {})
        self.assertEqual(next(n for n in flow["nodes"] if n["id"] == "runtime")["params"],
                         {mode: "deterministic", memory: 256})
        self.assertEqual(self.invoke("check", ref(row))["scope"], "graph")

    def test_nested_operator_edits_and_shared_policy_are_explicit(self):
        # A runtime can delegate the same values through three typed inputs.
        path = ("train", "runtime", "precision", "kernels", "int8_kernel")
        leaf = "runtime.int8_gemm"
        row = self.save({
            "kind": "workflow", "name": "独立算子",
            "nodes": {key: {"kind": key, "x": -300 * i, "y": 650} for i, key in enumerate(path[1:])},
            "connect": [{"source": b, "target": a, "port": b} for a, b in pairwise(path)],
        })
        row = self.save({
            "kind": "workflow", **ref(row),
            "nodes": {"runtime": {"params": {"runtime.compute_mode": "fast_int8",
                                             "runtime.kernel_profile": True, leaf: "fused"}}},
        })
        nodes = {n["kind"]: n["params"] for n in self.library.read(row["id"])["payload"]["nodes"]}
        self.assertEqual(nodes["precision"]["runtime.compute_mode"], "fast_int8")
        self.assertTrue(nodes["kernels"]["runtime.kernel_profile"])
        self.assertEqual(nodes["int8_kernel"], {leaf: "fused"})
        self.assertNotIn(leaf, nodes["runtime"])
        row = self.save({
            "kind": "workflow", **ref(row),
            "nodes": {"another": {"kind": "precision", "x": -120, "y": 840}},
            "connect": [{"source": "kernels", "target": "another", "port": "kernels"}],
        })
        with self.assertRaisesRegex(Problem, "共享"):
            self.invoke("plan", {"kind": "workflow", **ref(row),
                                 "nodes": {"runtime": {"params": {leaf: "legacy"}}}})
        row = self.save({"kind": "workflow", **ref(row), "nodes": {"int8_kernel": {"params": {leaf: "legacy"}}}})
        nodes = {n["id"]: n["params"] for n in self.library.read(row["id"])["payload"]["nodes"]}
        self.assertEqual(nodes["int8_kernel"], {leaf: "legacy"})

    def test_cli_actual_utf8_pipe_and_workspace_boundaries(self):
        def cli(home, action, raw, *args):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    "-m",
                    "lp_trainer",
                    "agent",
                    action,
                    "--home",
                    str(home),
                    "--input",
                    "-",
                    *args,
                ],
                input=raw,
                encoding="utf-8",
                capture_output=True,
                timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "HF_HUB_OFFLINE": "1"},
            )
            return proc.returncode, json.loads(proc.stdout)

        missing = self.folder / "未初始化"
        self.assertNotEqual(cli(missing, "roots", "{}")[0], 0)
        self.assertFalse(missing.exists())
        self.assertIn("error", cli(self.home, "plan", '{"kind":"model","kind":"workflow"}')[1])
        raw = json.dumps(self.data_change, ensure_ascii=False)
        code, preview = cli(self.home, "plan", raw)
        self.assertEqual(code, 0, preview)
        code, saved = cli(self.home, "apply", raw, "--digest", preview["digest"])
        self.assertEqual(code, 0, saved)
        self.assertEqual(self.library.read(saved["saved"]["id"])["name"], "图文对")
