"""Workflow compilation and Agent edits must agree on ownership and bound paths."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from lp_service.agent.workflow import block, starter, validate_flow
    from lp_service.catalog import capabilities
    from lp_service.compiler import compile_branch
    from lp_service.errors import Problem
    from lp_service.graph import Graph
    from lp_service.library_content import validate
    from lp_service.resources import Roots
except ModuleNotFoundError as exc:
    if exc.name != "tomli_w":
        raise
    raise unittest.SkipTest("lp-trainer[service] only") from None


class ServiceBindings(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.roots = Roots(self.folder / "home")
        self.flow = starter()
        self.nodes = {node["id"]: node for node in self.flow["nodes"]}

    def test_cache_only_is_not_a_model_binding(self):
        cache = self.roots.reference(self.roots.home / "cache", ["cache"])
        self.nodes["model"]["params"].update({"model.cache_dir": cache, "model.search_dirs": []})
        info, _ = validate_flow(self.roots, self.flow)
        self.assertIn(["model", "model.root"], info["unbound"]["train"])
        with self.assertRaises(Problem) as error:
            compile_branch(self.roots, self.flow, "model", "model")
        self.assertEqual(error.exception.info["field"], "model.root")

    def test_draft_and_agent_use_the_advertised_canvas_limits(self):
        from lp_service.agent.contract import Change

        limits = capabilities()["limits"]
        self.assertEqual(limits, {"nodes": 1000, "edges": 4000})
        schema = Change.model_json_schema()["properties"]
        self.assertEqual(schema["nodes"]["maxProperties"], limits["nodes"])
        self.assertEqual(schema["remove_nodes"]["maxItems"], limits["nodes"])
        for field in ("connect", "disconnect"):
            self.assertEqual(schema[field]["maxItems"], limits["edges"])

        # A real draft at both boundaries. All links are distinct and have compatible ports.
        nodes = [block(f"s{i}", "subset", 0, i) for i in range(995)]
        nodes.extend(block(f"d{i}", "dataset", 300, i) for i in range(5))
        edges = [dict(source=f"s{i}", target=f"d{j}", port="subset", out="subset")
                 for i in range(800) for j in range(5)]
        flow = {**self.flow, "nodes": nodes, "edges": edges, "target": ""}
        Graph(flow).validate_draft()
        self.assertEqual(validate(self.roots, "workflow", flow), {**limits, "targets": 0})
        for key, extra in (("nodes", block("extra", "subset", 0, 0)),
                           ("edges", dict(source="s800", target="d0", port="subset", out="subset"))):
            oversized = {**flow, key: [*flow[key], extra]}
            with self.subTest(key=key):
                with self.assertRaisesRegex(Problem, "工作流过大"):
                    Graph(oversized)
                with self.assertRaisesRegex(Problem, "工作流格式或大小不正确"):
                    validate(self.roots, "workflow", oversized)

    def test_implicit_model_root_preserves_search_and_file_priority(self):
        model = self.folder / "models"
        model.mkdir()
        ref = self.roots.add("models", model)
        params = self.nodes["model"]["params"]
        for name in ("tokenizer", "vae", "text_encoder", "transformer", "search_dirs", "root"):
            with self.subTest(name=name):
                directory = model / name
                directory.mkdir()
                path = ref + "/" + name
                if name in ("vae", "text_encoder", "transformer"):
                    (directory / "part.safetensors").touch()
                    path += "/part.safetensors"
                params["model." + name] = [path, ref] if name == "search_dirs" else path
                result = compile_branch(self.roots, self.flow, "model", "model")
                self.assertEqual(result.raw["model"]["root"], str(directory))
                self.assertEqual(result.cfg["model"]["root"], str(directory))
                info, _ = validate_flow(self.roots, self.flow)
                self.assertNotIn(["model", "model.root"], info["unbound"]["train"])

    def test_connected_module_owns_defaults_and_rejects_shared_duplicates_in_any_order(self):
        field = "training.batch_size"
        self.nodes["train"]["params"][field] = 8
        self.flow["nodes"].append(block("split", "batch", 0, 0))
        self.flow["edges"].append(dict(source="split", target="train", out="batch", port="batch"))
        _, active = validate_flow(self.roots, self.flow)
        self.assertNotIn(field, next(n for n in active["nodes"] if n["id"] == "train")["params"])
        self.assertEqual(self.nodes["train"]["params"][field], 8)
        self.flow["nodes"].append(block("shared", "value", 0, 0, **{field: 4}))
        self.flow["edges"].append(dict(source="shared", target="train", out="value", port="value"))
        del self.nodes["train"]["params"][field]
        for order in ("original", "reversed"):
            for check, args in ((validate_flow, ()), (compile_branch, ("train",))):
                with self.subTest(order=order, check=check.__name__):
                    with self.assertRaisesRegex(Problem, "重复设置") as error:
                        check(self.roots, self.flow, *args)
                    details = error.exception.info
                    self.assertEqual((details["node"], details["field"], details["port"]),
                                     ("shared", field, "value"))
            self.flow["edges"].reverse()

    def test_historical_start_is_checked_before_unbound_inputs(self):
        source = self.roots.home / "output" / "weights.safetensors"
        source.touch()
        ref = self.roots.reference(source, ["output"])
        node = block("init", "weights", 0, 0, **{"resume.weights": ref})
        node["origin"] = {"run_id": "old", "asset": "a"}
        self.flow["nodes"].append(node)
        self.flow["edges"].append(dict(source="init", target="train", port="initial", out="weights"))
        changed = {**node, "origin": {**node["origin"], "asset": "b"}}
        with patch("lp_service.history.make_start", return_value=changed):
            with self.assertRaisesRegex(Problem, "原始恢复来源已改变") as error:
                compile_branch(self.roots, self.flow, "train")
        self.assertEqual(error.exception.info["node"], "init")
        self.assertEqual(error.exception.info["field"], "resume.weights")
