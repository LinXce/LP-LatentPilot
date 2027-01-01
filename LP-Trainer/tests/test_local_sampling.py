"""Sampling has no dependency on a training row, output directory or optimizer."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import torch
from safetensors.torch import save_file
from torch import nn

from lp_service.errors import Problem
from lp_service.inspection import authorized
from lp_service.local_sampling import prepare, resolve
from lp_service.resources import Roots
from lp_service.trials import Trials
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError, file_stamp
from lp_trainer.methods.sample_projection import LocalWeights
from lp_trainer.models.moss import MossDiT
from lp_trainer.models.scope import limited_to
from lp_trainer.sample_weights import inspect_local
from tests.fixtures import DIT, tiny_pipeline


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name)
        tiny_pipeline(cls.home)
        cls.roots = Roots(cls.home / "store")
        cls.roots.add("models", cls.home / "model")
        cls.roots.add("data", cls.home / "data")
        cls.model = REGISTRY.get("moss_image_base")
        cls.base = cls.roots.reference(cls.home / "model", ("models",))
        cls.contract = json.loads(Path(__file__).with_name("contract-v1.json").read_text("utf8"))["local_sampling"]

    def setUp(self):
        self.output = self.roots.home / "output"
        self.lora = self.output / "A.safetensors"
        self.lokr = self.output / "B.safetensors"
        self.a = self.roots.reference(self.output, ("output",)) + "/A.safetensors"
        self.b = self.roots.reference(self.output, ("output",)) + "/B.safetensors"
        self.payload = {"components.base_model": self.model.id, "model.root": self.base}
        self.lib = Mock(roots=self.roots)
        self.lib.read.return_value = dict(kind="model", name="本机底模", revision=1, payload=self.payload)
        self.form = {**self.contract, "model": dict(id="a"*32, revision=1, group=0),
                     "assets": [self.a, self.b]}
        torch.manual_seed(21)
        self.down = torch.randn(3, 32)
        self.up = torch.randn(32, 3)
        self.left = torch.randn(4, 2)
        self.right = torch.randn(8, 16)
        save_file({"base_model.model.layers.0.proj.q.lora_A.weight": self.down,
                   "base_model.model.layers.0.proj.q.lora_B.weight": self.up}, self.lora,
                  metadata={"ss_network_alpha": "6"})
        self.write_lokr()

    def write_lokr(self):
        save_file({"layers.1.proj.k.lokr_w1": self.left, "layers.1.proj.k.lokr_w2": self.right}, self.lokr)

    def test_model_group_pin_and_no_training_or_output_dependency(self):
        self.lib.read.return_value.update(collection={"primary": 0, "entries": [
            {"name": "无效组", "params": {**self.payload, "model.root": self.base + "/gone"}},
            {"name": "分件", "params": self.payload}]})
        with self.assertRaises(ValueError):
            prepare(self.lib, self.form)
        for change in ({"group": -1}, {"revision": 9}, {"id": "not-a-model"}, {"group": True}):
            with self.assertRaises(Problem):
                prepare(self.lib, {**self.form, "model": {**self.form["model"], **change}})
        selected = {**self.form, "model": {**self.form["model"], "group": 1}}
        summary, req = prepare(self.lib, selected)
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["source"]["group"], "分件")
        self.assertEqual(summary["source"]["weights"][self.a]["adapter"], "lora")
        self.assertEqual(summary["source"]["weights"][self.b]["adapter"], "lokr")
        self.assertTrue(req["config"]["model"]["offline"])
        self.assertEqual(req["config"]["runtime"]["device"], "cpu")
        self.lib.store.get.assert_not_called()
        self.lib.store.snapshot.assert_not_called()
        with self.assertRaises(Problem):
            Trials(self.lib.store).launch("", {"plan": selected, "confirm": "changed"}, summary, "cpu", req)
        self.assertFalse((self.roots.home / "trials").exists())

    def test_only_explicit_base_or_authorized_safetensors(self):
        plan = {**self.form, "assets": [], "strengths": []}
        summary, req = prepare(self.lib, plan)
        self.assertEqual(summary["count"], 1)
        self.assertFalse(req["local"]["adapters"])
        for change in ({"assets": [str(self.lora)]}, {"assets": [self.a, self.a]},
                       {"assets": [self.base + "/../output/A.safetensors"]},
                       {"assets": [self.roots.reference(self.home / "data", ("data",))]},
                       {"assets": [self.base + "/transformer/config.json"]},
                       {"model": self.payload}, {"device": "cuda:8"}, {"config": {}},
                       {"sample": {**self.form["sample"], "guidance": 3, "negative_prompt": ""}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepare(self.lib, {**self.form, **change})
        self.lib.read.return_value["kind"] = "dataset"
        with self.assertRaises(Problem):
            prepare(self.lib, plan)

    def test_stale_weight_and_model_rejected_after_review(self):
        summary, req = prepare(self.lib, self.form)
        self.left *= .3
        self.write_lokr()
        updated, _ = prepare(self.lib, self.form)
        self.assertNotEqual(updated["confirm"], summary["confirm"])
        with limited_to(authorized(self.roots)), self.assertRaisesRegex(Problem, "本地权重已变化"):
            resolve(self.roots, req, req["config"], self.model)
        req["local"]["model"] = "changed"
        with limited_to(authorized(self.roots)), self.assertRaisesRegex(Problem, "底模文件发生变化"):
            resolve(self.roots, req, req["config"], self.model)

    def test_incompatible_and_mixed_layers_rejected_in_preview(self):
        bad = {"layers.0.proj.q.lora_A.weight": torch.ones(2, 31),
               "layers.0.proj.q.lora_B.weight": torch.ones(32, 2)}
        for patch in (bad, {**bad, "extra": torch.ones(1)},
                      {"layers.0.proj.q.lora_down.weight": self.down,
                       "layers.0.proj.q.lora_up.weight": self.up,
                       "layers.1.proj.k.lokr_w1": self.left, "layers.1.proj.k.lokr_w2": self.right}):
            save_file(patch, self.lora)
            with self.assertRaisesRegex(UserError, "不兼容"):
                prepare(self.lib, self.form)

    def test_mixed_matrix_fixed_seed_scaling_and_release(self):
        _, req = prepare(self.lib, self.form)
        with limited_to(authorized(self.roots)):
            resolve(self.roots, req, req["config"], self.model)
        backbone = MossDiT(DIT)
        x = torch.randn(2, 3, 32)
        original = {key: v.clone() for key, v in backbone.state_dict().items()}
        weights = LocalWeights(backbone, torch.device("cpu"), "fp32")
        q = backbone.layers[0].proj["q"]
        k = backbone.layers[1].proj["k"]
        self.assertFalse(any(p.requires_grad for p in backbone.parameters()))
        for strength in (-.5, 1., .8):
            weights.select(self.a, req["weights"][self.a], strength)
            actual = backbone.layers[0].proj["q"](x)
            expected = q(x) + nn.functional.linear(nn.functional.linear(x, self.down), self.up) * (2*strength)
            torch.testing.assert_close(actual, expected)
        weights.select(self.b, req["weights"][self.b], .6)
        self.assertIs(backbone.layers[0].proj["q"], q)
        expected = k(x) + nn.functional.linear(x, torch.kron(self.left, self.right)) * .6
        torch.testing.assert_close(backbone.layers[1].proj["k"](x), expected, rtol=1e-5, atol=1e-5)
        weights.select("", {}, 0)
        self.assertIs(backbone.layers[1].proj["k"], k)
        for key, tensor in backbone.state_dict().items():
            torch.testing.assert_close(tensor, original[key], rtol=0, atol=0)

    def test_factored_lokr_and_nonfinite_matrices(self):
        a, b = torch.randn(8, 2), torch.randn(2, 16)
        def item():
            save_file({"layers.1.proj.k.lokr_w1": self.left, "layers.1.proj.k.lokr_w2_a": a,
                       "layers.1.proj.k.lokr_w2_b": b, "layers.1.proj.k.alpha": torch.tensor(1.)}, self.lokr)
            return dict(path=str(self.lokr), stamp=file_stamp(self.lokr.stat()),
                        checked=inspect_local(self.lokr, self.model, DIT))
        net = MossDiT(DIT)
        layer = net.layers[1].proj["k"]
        weights = LocalWeights(net, torch.device("cpu"), "fp32")
        weights.select(self.b, item(), 1.)
        x = torch.randn(3, 32)
        expected = layer(x) + nn.functional.linear(x, torch.kron(self.left, a @ b)) * .5
        torch.testing.assert_close(net.layers[1].proj["k"](x), expected, rtol=1e-5, atol=1e-5)
        weights.reset()
        a[0, 0] = float("inf")
        with self.assertRaisesRegex(UserError, "非法数值"):
            weights.select(self.b, item(), 1.)
        self.assertIs(net.layers[1].proj["k"], layer)
