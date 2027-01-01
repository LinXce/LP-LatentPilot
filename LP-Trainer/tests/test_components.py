"""Public selection, preflight, staged binding and snapshot compatibility."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from safetensors import safe_open

from lp_trainer import checkpoint, config
from lp_trainer.cache import encode
from lp_trainer.cli import main
from lp_trainer.components import registry
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json, sha256, write_json
from lp_trainer.run import prepare, reopen
from tests.fixtures import tiny_pipeline

BASE = "moss_image_base"
SFT = "moss_image_sft"


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "config.toml"
        self.enterContext(patch.dict(os.environ, {
            "HF_HOME": str(self.root / "hf"), "HF_HUB_OFFLINE": "1", "LP_TRAINER_MODELS": ""}))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def load(self, options="", **kwargs):
        self.path.write_text("schema_version=1\n" + options, encoding="utf8")
        return config.load(self.path, models_only=True, **kwargs)

    def test_default_legacy_explicit_and_inference(self):
        cases = (
            ("", BASE),
            ('architecture="moss_image"\nvariant="sft"', SFT),
            ('[components]\nbase_model="moss_image_sft"', SFT),
            ('[model]\nroot="MOSS-Image-SFT"', SFT),
            ('[model]\nroot="MOSS-Image-Base"', BASE),
            ('variant="base"\n[model]\nroot="MOSS-Image-SFT"', BASE),
            ('[components]\nbase_model="moss_image_sft"\n[model]\nroot="MOSS-Image-Base"', SFT),
        )
        for options, expected in cases:
            with self.subTest(options):
                cfg = self.load(options)
                self.assertEqual(cfg["components"]["base_model"], expected)
                self.assertEqual(cfg["architecture"], "moss_image")
                self.assertEqual(cfg["variant"], registry.REGISTRY.get(expected).variant)
        self.assertEqual(self.load(base_model=SFT), self.load('variant="sft"'))
        self.assertEqual(self.load('variant="sft"'), self.load('components.base_model="moss_image_sft"'))

    def test_conflicts_unknown_and_invalid_types_fail_closed(self):
        for options in ('components.base_model="unknown"', 'components.base_model=""',
                        'components.base_model=["moss_image_base"]', 'components="moss_image_sft"',
                        'architecture="other"', 'variant=1', 'components.other="x"',
                        'architecture="other"\ncomponents.base_model="moss_image_sft"',
                        'variant="base"\ncomponents.base_model="moss_image_sft"'):
            with self.subTest(options), self.assertRaises(UserError):
                self.load(options)
        with self.assertRaisesRegex(UserError, "--base-model"):
            self.load('components.base_model="moss_image_base"', base_model=SFT)
        with self.assertRaisesRegex(UserError, "variant"):
            self.load('variant="sft"', base_model=BASE)
        with self.assertRaisesRegex(UserError, "base_model"):
            config.schema("other")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_registry_rejects_duplicates_and_invalid_keys(self):
        base = registry.REGISTRY.default
        for other in (base, replace(base, variant="other"), replace(base, id="alias"),
                      replace(base, id="../bad", variant="test"),
                      replace(base, id="bad", variant="test", stride=0)):
            with self.subTest(other), self.assertRaises(ValueError):
                registry.Registry((base, other), default=base.id)
        with self.assertRaises(ValueError):
            registry.Registry((base,), default="missing")
        with self.assertRaises(TypeError):
            registry.REGISTRY.models["alias"] = base

    def test_pixel_and_projection_consumers_do_not_bootstrap_models(self):
        # Use a clean interpreter. Other tests already have the registry and Torch in memory.
        program = """import sys
from lp_trainer.data import pixels
assert not {'torch', 'lp_trainer.components.registry', 'lp_trainer.data.samples'} & sys.modules.keys()
from lp_trainer.models import cuda_ops
assert not {'lp_trainer.models.quant', 'lp_trainer.models.int8_kernels'} & sys.modules.keys()
from lp_trainer.models import encoders, qwen_vae
assert not {'lp_trainer.components.registry', 'lp_trainer.data.samples'} & sys.modules.keys()
"""
        subprocess.run([sys.executable, "-B", "-c", program], check=True, timeout=45,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_catalog_and_schema_are_static(self):
        program = """import sys, socket
def deny(*a, **k):
    raise AssertionError("network")
socket.socket.connect = deny
from lp_trainer.cli import main
assert main(sys.argv[1:]) == 0
assert not {'torch', 'transformers', 'diffusers', 'lp_trainer.models.moss'} & sys.modules.keys()
"""
        for command in (["components"], ["schema", "--base-model", SFT]):
            output = subprocess.check_output([sys.executable, "-B", "-c", program, *command],
                                             encoding="utf8")
            info = json.loads(output)
            if command[0] == "components":
                self.assertEqual(info["default"], BASE)
                self.assertEqual([m["id"] for m in info["base_models"]], [BASE, SFT, "anima", "krea2"])
            else:
                self.assertEqual(info["components"], registry.REGISTRY.catalog())
                self.assertEqual(info["base_model"], SFT)
                self.assertEqual(info["fields"]["components.base_model"]["default"], SFT)
                self.assertEqual(info["fields"]["variant"]["default"], "sft")
                self.assertEqual(info["fields"]["runtime.offload_blocks"]["maximum"], 42)

    def test_named_dit_folder_cannot_silently_override_a_selection(self):
        pipeline = self.root / "MOSS-Image-SFT/transformer"
        pipeline.mkdir(parents=True)
        (pipeline / "model.safetensors").touch()
        paths = ("MOSS-Image-SFT/transformer/model.safetensors", "MOSS-Image-SFT/transformer")
        for source in paths:
            options = f'[model]\ntransformer="{source}"'
            self.assertEqual(self.load(options)["variant"], "sft")
            cfg = self.load(options, base_model=BASE)
            with self.assertRaisesRegex(UserError, "transformer"):
                registry.for_config(cfg).plan(cfg["model"])
        named = self.root / "custom"
        named.mkdir()
        (named / "moss-image-base-dit.safetensors").touch()
        cfg = self.load('[model]\ntransformer="custom"', base_model=SFT)
        with self.assertRaisesRegex(UserError, "transformer"):
            registry.for_config(cfg).plan(cfg["model"])

    def test_rejects_asset_plan_for_another_component(self):
        cfg = self.load()
        plan = registry.REGISTRY.get(BASE).plan(cfg["model"])
        with self.assertRaisesRegex(UserError, "安装计划"):
            registry.REGISTRY.get(SFT).resolve(cfg["model"], full=True, acquire=True, plan=plan)

    def test_plan_selects_pinned_repo_and_rejects_incompatible_filename(self):
        for key, suffix in ((BASE, "Base"), (SFT, "SFT")):
            self.load('[model]\nroot="missing"')
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["plan", "--config", str(self.path), "--base-model", key]), 0)
            event = json.loads(output.getvalue().removeprefix("[LP_EVENT] "))
            self.assertEqual(event["base_model"], key)
            self.assertTrue(event["repo"].endswith("MOSS-Image-" + suffix))
            self.assertTrue(event["missing"])
        (self.root / "moss-image-base-dit.safetensors").touch()
        cfg = self.load('[model]\ntransformer="moss-image-base-dit.safetensors"', base_model=SFT)
        with self.assertRaisesRegex(UserError, "transformer"):
            registry.for_config(cfg).plan(cfg["model"])
        self.assertFalse((self.root / "hf").exists())
        self.assertFalse((self.root / "runs").exists())


class SnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.path = tiny_pipeline(cls.root)

    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def fit(self, cfg):
        run = prepare(cfg)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run

    def test_foreign_lora_fails_before_acquisition(self):
        import torch
        from safetensors.torch import save_file

        cfg = config.load(self.path)
        path = self.root / "other.safetensors"
        save_file({"head.alpha": torch.tensor(4.0)}, path, metadata={"architecture": "other"})
        cfg["resume"]["weights"] = str(path)
        with (patch("lp_trainer.models.inputs.describe", side_effect=AssertionError("acquisition")),
              self.assertRaisesRegex(UserError, "架构")):
            prepare(cfg)

    def test_stages_and_resume_bound_to_selected_model(self):
        cfg = config.load(self.path, base_model=SFT)
        run = self.fit(cfg)
        saved = run.directory / "checkpoints/step_00000002"
        self.assertEqual(checkpoint.inspect_state(saved)["identity"]["base_model"], SFT)
        for file in ("resolved.json", "training.started", "result.json", "exports/same.json",
                     "checkpoints/step_00000002/manifest.json"):
            self.assertEqual(read_json(run.directory / file)["base_model"], SFT)
        with safe_open(run.directory / "exports/same.safetensors", framework="pt") as file:
            self.assertEqual(file.metadata()["base_model"], SFT)
            self.assertEqual(file.metadata()["variant"], "sft")
        wrong = config.load(self.path, base_model=BASE)
        with self.assertRaises(UserError):
            reopen(wrong, run.directory, run.run_id)
        wrong["resume"]["state"] = str(saved)
        before = set((self.root / "runs").iterdir())
        with (patch("lp_trainer.models.inputs.describe", side_effect=AssertionError("acquisition")),
              self.assertRaisesRegex(UserError, "base_model")):
            prepare(wrong)
        self.assertEqual(before, set((self.root / "runs").iterdir()))
        record = read_json(saved / "manifest.json")
        write_json(saved / "manifest.json", {**record, "base_model": BASE})
        with self.assertRaisesRegex(UserError, "底模"):
            checkpoint.inspect_state(saved)

    def test_pre_component_v2_resume_keeps_all_other_checks(self):
        cfg = config.load(self.path)
        run = self.fit(cfg)
        saved = run.directory / "checkpoints/step_00000002"
        state, meta = read_json(saved / "state.json"), read_json(saved / "manifest.json")
        identity = state["identity"]
        for k in ("base_model", "adapter", "contract"):
            identity.pop(k)
            meta.pop(k)
        identity["version"] = "0.1.0.dev1"
        write_json(saved / "state.json", state)
        meta["files"]["state.json"] = {"size": (saved / "state.json").stat().st_size,
                                       "sha256": sha256(saved / "state.json")}
        write_json(saved / "manifest.json", meta)
        source_hash = sha256(saved / "state.json")
        for k, v in (("data", "bad"), ("components", {}), ("version", "0.1.0.dev0"),
                     ("environment", {}), ("settings", "bad"), ("execution", "deterministic-v1")):
            with self.subTest(k), self.assertRaises(UserError):
                checkpoint.verify_identity({**identity, k: v}, run.identity)
        resume = config.load(self.path, base_model=BASE)
        resume["resume"]["state"] = str(saved)
        result = self.fit(resume)
        self.assertEqual(read_json(result.directory / "training.started")["start_step"], 2)
        self.assertEqual(read_json(result.directory / "result.json")["step"], 4)
        self.assertEqual(sha256(saved / "state.json"), source_hash)
