"""A different, test-only image family must work without any MOSS asset or layer."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.cli import check
from lp_trainer.components import registry
from lp_trainer.components.base import BaseModel, CacheKeys, Field, Support
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.run import prepare, reopen


class TinyPlan:
    def summary(self):
        return {"missing": [], "download_bytes": 0}


class TinyImage(BaseModel):
    support = (Support("lora", precisions=("fp32",), devices=("cpu",),
                       option_overrides=(("rank", Field(2, "秩", minimum=1, maximum=4)),)),)

    def fields(self):
        return {"training.multiplier": Field(0.5, "测试系数", minimum=0.01)}

    def plan(self, model):
        return TinyPlan()

    def resolve(self, model, *, full, acquire=False, emit=None, plan=None):
        return {"network": {"digest": "tiny-v1", "files": []}}

    def targets(self, cfg, parts, options):
        return {"head": (4, 4)}

    def cache_keys(self, cfg, parts):
        return CacheKeys(("tiny-visual-v1",), ("tiny-words-v1",), ("tiny-mask-v1",))

    def valid_shape(self, cfg, parts, sample, kind, shape):
        if kind == "text":
            return list(shape) == [4]
        w, h = sample["bucket"]
        return list(shape) == [1, h // self.stride, w // self.stride]

    def encoder(self, kind, run, device, pending):
        if kind == "text":
            return lambda item: torch.full((4,), float(len(item["prompt"])))
        return lambda item: torch.ones(1, item["bucket"][1] // self.stride,
                                       item["bucket"][0] // self.stride)

    def build(self, run, device):
        return TinySession(run, device)


class TinySession:
    offloaded = 0

    def __init__(self, run, device):
        self.run, self.device = run, device
        self.model = nn.Sequential()
        self.model.add_module("head", nn.Linear(4, 4, bias=False).to(device))

    def enable_training(self, *, preserve_rng):
        self.model.train()

    def loss(self, reader, indices, generator):
        item = self.run.inputs["samples"][indices[0]]
        image, text = reader.load(item, self.device)
        mask = reader.tensor(item, "mask", self.device)
        return (self.model(text) - (image * mask).mean()).square().mean() * self.run.cfg[
            "training"]["multiplier"]

    def preview(self, reader, step, epoch):
        item = self.run.inputs["conditions"]["0"]
        features = reader.tensor(item, "text", self.device)
        with torch.no_grad():
            output = self.model(features).mean().item()
        self.run.emit("tiny_preview", step=step, epoch=epoch, output=output)
        return 0


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "images").mkdir()
        Image.new("RGBA", (72, 72), (60, 0, 20, 200)).save(self.root / "images/a.png")
        self.path = self.root / "tiny.toml"
        self.path.write_text("""schema_version = 1
[components]
base_model = "tiny"
[data]
directory = "images"
caption_format = "fixed"
fixed_caption = "blue"
resolution = 72
alpha_mask = true
[training]
precision = "fp32"
max_steps = 2
save_every = 1
[runtime]
device = "cpu"
cache_dir = "cache"
[output]
name = "tiny"
[sample]
prompts = ["test"]
width = 72
height = 72
""", encoding="utf8")
        tiny = TinyImage("tiny", "Test image", "tiny_net", "base", 8)
        combined = registry.Registry((*registry.REGISTRY.models.values(), tiny),
                                     default=registry.REGISTRY.default.id)
        self.enterContext(patch.object(registry, "REGISTRY", combined))
        self.enterContext(redirect_stdout(io.StringIO()))
        for name in ("models.inputs.describe", "models.moss.load_dit", "models.encoders.Images",
                     "models.encoders.Captions", "sampling.preview", "objectives.flow_loss"):
            self.enterContext(patch("lp_trainer." + name, side_effect=AssertionError(name)))

    def fit(self, cfg):
        run = prepare(cfg)
        run = reopen(cfg, run.directory, run.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run

    def test_independent_defaults_and_unknown_family_parameters(self):
        schema = config.schema("tiny")
        self.assertEqual(schema["fields"]["lora.rank"]["default"], 2)
        self.assertIn("training.multiplier", schema["fields"])
        for key in ("data.resolution", "sample.width", "sample.height"):
            self.assertEqual(schema["fields"][key]["multiple_of"], 8)
            self.assertEqual(config.schema()["fields"][key]["multiple_of"], 16)
        for name in ("model.transformer", "runtime.offload_blocks", "lora.blocks", "sample.shift"):
            self.assertNotIn(name, schema["fields"])
        self.assertNotIn("training.multiplier", config.schema()["fields"])
        with self.path.open("a", encoding="utf8") as f:
            f.write("shift=5\n")
        with self.assertRaisesRegex(UserError, "sample.shift"):
            config.load(self.path)

    def test_alternate_stride_cache_layout_loss_preview_export_and_resume(self):
        cfg = config.load(self.path)
        check(cfg)
        run = self.fit(cfg)
        self.assertEqual(run.inputs["samples"][0]["bucket"], [72, 72])
        self.assertEqual(set(run.parts), {"network"})
        self.assertIn("tiny_preview", (run.directory / "events.jsonl").read_text(encoding="utf8"))
        weight = run.directory / "exports/tiny.safetensors"
        with safe_open(weight, framework="pt") as f:
            self.assertEqual(f.metadata()["architecture"], "tiny_net")
            self.assertEqual(f.metadata()["base_model"], "tiny")
            self.assertTrue(f.get_tensor("head.lora_up.weight").abs().sum() > 0)
        resume = config.load(self.path)
        resume["resume"]["state"] = str(run.directory / "checkpoints/step_00000001")
        with patch.object(TinyImage, "encoder", side_effect=AssertionError("cache miss")):
            other = self.fit(resume)
        self.assertEqual(read_json(other.directory / "training.started")["start_step"], 1)
        updated = load_file(other.directory / "exports/tiny.safetensors")
        for k, v in load_file(weight).items():
            self.assertTrue(torch.equal(v, updated[k]))
        init = config.load(self.path)
        init["resume"]["weights"] = str(weight)
        self.assertEqual(read_json(self.fit(init).directory / "training.started")["start_step"], 0)
