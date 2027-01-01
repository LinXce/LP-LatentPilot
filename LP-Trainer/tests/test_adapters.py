"""A test-only adapter proves that selection changes actual training behavior."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.cli import main, sequence
from lp_trainer.components import registry
from lp_trainer.components.adapters.base import Adapter
from lp_trainer.components.adapters.lokr import LOKR
from lp_trainer.components.adapters.structured import BUTTERFLY, LOHA
from lp_trainer.components.adapters.lora import LORA
from lp_trainer.components.base import Field
from lp_trainer.components.moss_image import MODELS, MossImage
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.methods.parameters import restore_parameters
from lp_trainer.run import STAGES, prepare, reopen
from tests.fixtures import tiny_pipeline

BASE, SFT = MODELS


class ScaleBackbone(MossImage):
    support = (*BASE.support, replace(BASE.support[0], adapter="scale", precisions=("fp32",),
                                     devices=("cpu",), storage=("native",), optimizers=("adamw",),
                                     schedules=("constant",)))


class Scale(Adapter):
    def fields(self):
        return {"initial": Field(1., "初始倍率", minimum=0.1, maximum=2.)}

    def check_source(self, path, model):
        with safe_open(path, framework="numpy") as file:
            if (file.metadata() or {}).get("adapter") != self.id:
                raise UserError("scale 权重类型不匹配")

    def check_layout(self, options, layout, weights):
        if weights:
            with safe_open(weights, framework="numpy") as file:
                if set(file.keys()) != {f"{name}.gain" for name in layout}:
                    raise UserError("scale 参数路径不匹配")

    def bind(self, run, backbone, layout, device):
        return ScaleBinding(run, backbone, layout, device)


class ScaledProjection(nn.Module):
    def __init__(self, original, value, device):
        super().__init__()
        self.frozen = original
        self.gain = nn.Parameter(torch.tensor(value, device=device))

    def forward(self, x):
        return self.frozen(x) * self.gain


class ScaleBinding:
    preserve_rng = False

    def __init__(self, run, backbone, layout, device):
        self.run = run
        self.params = {}
        backbone.requires_grad_(False)
        for name in layout:
            layer = ScaledProjection(backbone.get_submodule(name), run.cfg["scale"]["initial"], device)
            backbone.set_submodule(name, layer, strict=True)
            self.params[f"{name}.gain"] = layer.gain
        self.layer_count = len(layout)

    def initialize(self, path):
        restore_parameters(load_file(path), self.params)

    def export(self, step, final, ema):
        target = self.run.directory / f"scale-{step}.safetensors"
        save_file(ema or self.params, target, metadata={"adapter": "scale"})
        return target


SCALE = Scale("scale", "Test scale")
TEST_MODEL = ScaleBackbone(BASE.id, BASE.label, BASE.architecture, BASE.variant, BASE.stride)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.legacy = tiny_pipeline(cls.root)
        cls.path = cls.root / "scale.toml"
        cls.path.write_text(cls.legacy.read_text(encoding="utf8").replace(
            "[lora]\nrank = 4\nalpha = 4", '[components]\nadapter = "scale"\n[scale]\n'
            'targets = "qv"\nblocks = [1]\ninitial = 1.0'), encoding="utf8")

    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.enterContext(redirect_stdout(io.StringIO()))

    def with_scale(self):
        test = registry.Registry((TEST_MODEL, SFT), default=BASE.id, adapters=(LORA, LOKR, LOHA, BUTTERFLY, SCALE))
        self.enterContext(patch.object(registry, "REGISTRY", test))
        return test

    def fit(self, cfg):
        run = prepare(cfg)
        run = reopen(cfg, run.directory, run.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run

    def test_builtins_keep_lora_defaults_and_legacy_configs(self):
        old = config.load(self.legacy)
        self.assertEqual(old["components"], {"base_model": BASE.id, "adapter": "lora"})
        self.assertEqual(old, config.load(self.legacy, adapter="lora"))
        for model in MODELS:
            info = config.schema(model.id, "lora")
            matrix = info["components"]["compatibility"]
            self.assertEqual(info["fields"]["components.adapter"]["choices"], ("lora", "lokr", "loha", "boft"))
            self.assertEqual(info["fields"]["lora.rank"]["default"], 16)
            self.assertIn(info["compatibility"], matrix)
            for key, choices in info["compatibility"]["choices"].items():
                self.assertEqual(list(info["fields"][key]["choices"]), choices)
        self.assertEqual([item["id"] for item in registry.REGISTRY.catalog()["adapters"]], ["lora", "lokr", "loha", "boft"])
        for value in ("dora", "missing", "", 1, False, ["lora"]):
            with self.subTest(value), self.assertRaisesRegex(UserError, "adapter"):
                config.load(self.legacy, adapter=value)

    def test_registry_rejects_invalid_declarations(self):
        for methods in ((SCALE,), (LORA, LORA), (replace(LORA, revision=False),),
                        (LORA, replace(SCALE, id="../scale")), (LORA, replace(SCALE, id="training"))):
            with self.subTest(methods), self.assertRaises(ValueError):
                registry.Registry(MODELS, default=BASE.id, adapters=methods)

    def test_matrix_controls_schema_and_early_validation(self):
        self.with_scale()
        data = config.schema(BASE.id, "scale")
        self.assertEqual(data["fields"]["components.adapter"]["choices"], ("lora", "lokr", "loha", "boft", "scale"))
        self.assertEqual(data["fields"]["training.precision"]["default"], "fp32")
        self.assertEqual(data["fields"]["runtime.device"]["choices"], ("cpu",))
        self.assertIn("scale.blocks", data["fields"])
        self.assertNotIn("lora.rank", data["fields"])
        self.assertNotIn("scale.initial", config.schema(BASE.id)["fields"])
        with self.assertRaisesRegex(UserError, "不支持"):
            config.schema(SFT.id, "scale")
        with self.assertRaisesRegex(UserError, "--adapter"):
            config.load(self.path, adapter="lora")
        with self.assertRaisesRegex(UserError, "lora"):
            config.load(self.legacy, adapter="scale")
        with (patch("lp_trainer.models.inputs.describe", side_effect=AssertionError("acquire")),
              patch("lp_trainer.models.discovery.plan_models", side_effect=AssertionError("plan"))):
            for action in ("plan", "fetch", "check", "prepare", "run"):
                with self.subTest(action):
                    self.assertEqual(main([action, "--config", str(self.path),
                                           "--base-model", SFT.id]), 2)
            cfg = config.load(self.path)
            cfg["training"]["optimizer"] = "lion"
            with self.assertRaisesRegex(UserError, "optimizer"):
                prepare(cfg)

    def test_cli_query_and_stage_arguments_bind_both_ids(self):
        self.with_scale()
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["schema", "--base-model", BASE.id, "--adapter", "scale"]), 0)
        self.assertEqual(json.loads(out.getvalue())["adapter"], "scale")
        run = prepare(config.load(self.path))
        with (patch("lp_trainer.cli.subprocess.Popen") as process,
              patch("lp_trainer.cli.verify_stage") as verified):
            process.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(sequence(run, self.path, debug=False), 0)
        self.assertEqual([c.args[1] for c in verified.call_args_list], list(STAGES))
        self.assertEqual(len(process.call_args_list), len(STAGES))
        for call, stage in zip(process.call_args_list, STAGES, strict=True):
            args = call.args[0]
            self.assertIn(stage, args)
            self.assertIn("-P", args)
            self.assertEqual(args[args.index("--adapter") + 1], "scale")
            self.assertEqual(args[args.index("--base-model") + 1], BASE.id)
        with self.assertRaises(UserError):
            reopen(config.load(self.legacy), run.directory, run.run_id)

    def test_displayed_requirements_and_live_checks_match(self):
        schema = config.schema(BASE.id, "lora")
        rules = schema["compatibility"]["requirements"]
        modes = schema["fields"]["runtime.compute_mode"]["choices"]
        expected = [
            ({"runtime.low_vram": True}, {"runtime.device": "cuda"}),
            ({"runtime.low_vram": True}, {"training.gradient_checkpointing": True}),
            ({"sample.decode_device": "cuda"}, {"runtime.device": "cuda"}),
            ({"runtime.activation_offload": True}, {"training.gradient_checkpointing": True}),
            ({"runtime.auto_checkpoint": True}, {"training.gradient_checkpointing": True}),
        ]
        for mode in modes:
            if mode.startswith("fast_"):
                expected.extend(({"runtime.compute_mode": mode}, required) for required in
                                ({"runtime.device": "cuda"}, {"training.precision": "bf16"}))
        self.assertCountEqual([(rule["when"], rule["requires"]) for rule in rules], expected)
        for rule in rules:
            options = config.load(self.legacy)
            options["runtime"]["device"] = "cuda"
            options["training"]["precision"] = "bf16"
            for path, value in rule["when"].items():
                group, key = path.split(".")
                options[group][key] = value
            for path, value in rule["requires"].items():
                group, key = path.split(".")
                options[group][key] = {True: False, "cuda": "cpu", "bf16": "fp32"}[value]
            with (self.subTest(rule), patch("lp_trainer.models.inputs.describe",
                                            side_effect=AssertionError("acquisition")),
                  self.assertRaisesRegex(UserError, rule["detail"])):
                prepare(options)
            for path, value in rule["requires"].items():
                group, key = path.split(".")
                options[group][key] = value
            registry.REGISTRY.resolve(options).validate_choices(options)

    def test_in_memory_stage_binding_rejects_config_changes(self):
        self.with_scale()
        run = prepare(config.load(self.path))
        run.cfg["components"]["adapter"] = "lora"
        with self.assertRaisesRegex(UserError, "绑定"), run.stage("cache-latents"):
            self.fail("stage should not start")
        self.assertFalse((run.directory / "active.json").exists())

    def test_foreign_metadata_and_invalid_adapter_revisions_fail_early(self):
        for k, v in (("adapter", "lokr"), ("network_type", "other"), ("adapter_revision", "2")):
            path = self.root / f"bad-{k}.safetensors"
            save_file({"head.alpha": torch.tensor(4.)}, path, metadata={k: v})
            cfg = config.load(self.legacy)
            cfg["resume"]["weights"] = str(path)
            with (self.subTest(k), patch("lp_trainer.models.inputs.describe",
                                         side_effect=AssertionError("acquisition")),
                  self.assertRaisesRegex(UserError, "微调算法")):
                prepare(cfg)

    def test_non_lora_training_and_resume_do_not_call_lora(self):
        self.with_scale()
        for name in ("methods.lora.attach", "methods.lora_weights.initialize_weights",
                     "methods.lora_weights.export_lora", "components.adapters.lora.LoRA.check_layout",
                     "components.adapters.lora.LoRA.projection_export"):
            self.enterContext(patch("lp_trainer." + name, side_effect=AssertionError(name)))
        run = self.fit(config.load(self.path))
        self.assertEqual(run.identity["adapter"], "scale")
        self.assertEqual(read_json(run.directory / "result.json")["adapter"], "scale")
        original = load_file(run.directory / "scale-4.safetensors")
        self.assertEqual(set(original), {"layers.1.proj.q.gain", "layers.1.proj.v.gain"})
        self.assertTrue(any(value.item() != 1 for value in original.values()))
        resume = config.load(self.path)
        resume["resume"]["state"] = str(run.directory / "checkpoints/step_00000002")
        resumed = self.fit(resume)
        for name, value in load_file(resumed.directory / "scale-4.safetensors").items():
            self.assertTrue(torch.equal(value, original[name]))
        init = config.load(self.path)
        init["resume"]["weights"] = str(run.directory / "scale-4.safetensors")
        self.assertEqual(read_json(self.fit(init).directory / "training.started")["start_step"], 0)
        for kind in ("state", "weights"):
            cfg = config.load(self.legacy)
            cfg["resume"][kind] = (resume if kind == "state" else init)["resume"][kind]
            with (self.subTest(kind), patch("lp_trainer.models.inputs.describe",
                                           side_effect=AssertionError("acquisition")),
                  self.assertRaisesRegex(UserError, "adapter|算法")):
                prepare(cfg)

    def test_partial_trainable_binding_rejected(self):
        self.with_scale()
        run = prepare(config.load(self.path))
        with (patch.object(Scale, "bind", return_value=SimpleNamespace(
                params={"unknown": nn.Parameter(torch.zeros(1))}, preserve_rng=False)),
              self.assertRaisesRegex(UserError, "参数清单")):
            run.selection.build(run, torch.device("cpu"))
