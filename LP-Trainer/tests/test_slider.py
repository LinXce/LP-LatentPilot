"""Directional LoRA invariants and two end-to-end offline MOSS resumes."""

import io
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.core import train, update
from lp_trainer.data.samples import check_data, scan
from lp_trainer.files import UserError, read_json
from lp_trainer.identity import settings_digest, snapshot_defaults
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.recovery import recover_exports
from lp_trainer.run import prepare, reopen
from lp_trainer.slider import Slider
from lp_trainer.stages import verify_stage
from lp_trainer.validation import preflight
from tests.fixtures import tiny_pipeline


class ToyFlow(nn.Module):
    """Velocity = adapter(x) + encoded condition. Checkpoint explicitly replays the adapter."""

    def __init__(self):
        super().__init__()
        base = nn.Linear(1, 1, bias=False)
        base.weight.data.zero_()
        self.layer = LoRALinear(base, 1, 2., "cpu", 0.)
        self.layer.down.data.fill_(1.)
        self.calls = []

    def forward(self, latent, time, context, context_mask=None):
        def project(x):
            self.calls.append((self.layer.scale, self.training, torch.is_grad_enabled()))
            return self.layer(x)
        out = checkpoint(project, latent, use_reentrant=False) if self.training else project(latent)
        return out + context.reshape(-1, 1, 1, 1)


class SliderMath(unittest.TestCase):
    def setUp(self):
        self.model = ToyFlow()
        run = SimpleNamespace(cfg={"data": dict(slider_mode="text", slider_strength=1.25,
                                              slider_steps=2, slider_guidance=.5), "training": {}})
        self.session = SimpleNamespace(model=self.model, run=run, device=torch.device("cpu"))
        self.s = Slider(self.session, SimpleNamespace(targets={"p": self.model.layer}))
        self.session.slider = self.s

    def directions(self):
        x = torch.ones(1, 1, 1, 1)
        times = torch.tensor([500.])
        args = [torch.tensor([v]) for v in (.25, 2., -1.)]
        return self.s.teacher(x, times, *args), times, times / 1000, args[0], None

    def test_frozen_teacher_and_exact_symmetric_velocity(self):
        self.model.layer.up.data.fill_(9.)
        (plus, minus), *_ = self.directions()
        self.assertIs(plus.noisy, minus.noisy)
        self.assertEqual(plus.noisy.item(), .875)
        self.assertEqual((plus.target.item(), minus.target.item()), (1.75, -1.25))
        self.assertEqual(self.model.calls, [(0., False, False)] * 5)
        self.assertFalse(plus.target.requires_grad)
        self.assertEqual(self.model.layer.scale, 2.)
        self.assertTrue(self.model.training)

    def test_gradient_sign_through_replay_and_single_update(self):
        self.s.prepare = lambda *a: self.directions()
        params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        opt = torch.optim.SGD(params.values(), lr=.01)
        loss, norm, count = update(self.session, params, opt, {"max_grad_norm": 0}, None, [[0]], "cpu", None)
        self.assertEqual((loss, count), (2.25, 1))
        # Both gradients are -2 * 1.5 * 2.5 * .875. One averaged optimizer update.
        self.assertAlmostEqual(norm, 6.5625)
        self.assertAlmostEqual(self.model.layer.up.item(), .065625)
        self.assertEqual([s for s, on, _ in self.model.calls if on], [2.5, 2.5, -2.5, -2.5])
        self.assertEqual(self.model.layer.scale, 2.)

    def test_pair_shares_time_noise_prompt_and_restores_on_error(self):
        self.s.data.update(slider_mode="paired", caption_dropout=.5)
        self.session.keep_caption_lengths = False
        positive = dict(latents=2, weight=1., text=4, negative=dict(latents=-1))
        self.session.run.inputs = {"samples": [positive], "conditions": {"empty": {"text": 0}}}
        reads = []
        def read(row, key, device):
            reads.append(key)
            return torch.full((1, 1, 1, 1) if key == "latents" else (1, 1, 1), float(row[key]))
        prepared = self.s.prepare(SimpleNamespace(tensor=read), [0], torch.Generator().manual_seed(12))
        (plus, minus), _, sigma, *_ = prepared
        self.assertAlmostEqual((plus.target - minus.target).item(), -3., places=5)
        self.assertAlmostEqual((plus.noisy - minus.noisy).item(), 3. * (1 - sigma.item()), places=5)
        self.assertEqual(reads.count("text"), 1)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with self.s.loss(prepared, 1):
                raise RuntimeError("abort")
        self.assertEqual(self.model.layer.scale, 2.)
        with self.assertRaisesRegex(RuntimeError, "teacher"):
            with patch.object(self.model, "forward", side_effect=RuntimeError("teacher")):
                self.directions()
        self.assertTrue(self.model.training)
        self.assertEqual(self.model.layer.scale, 2.)

    def test_protection_signed_anchor_cost_and_gradients(self):
        self.s.data.update(slider_protect="tree", slider_protect_weight=.3)
        self.session.run.inputs = {"conditions": {"slider_protect": {}}}
        reader = SimpleNamespace(tensor=lambda *args: torch.ones(1, 1, 1))
        self.model.layer.up.data.fill_(.4)
        self.s._text = lambda *args: self.directions()
        prepared = self.s.prepare(reader, [0], None)
        a, b, c, d = prepared[0]
        self.assertIs(c.noisy, a.noisy)
        self.assertIs(c.target, d.target)
        self.assertFalse(c.target.requires_grad)
        self.assertEqual(self.model.calls, [(0., False, False)] * 6)
        # Intentionally unequal pair: the protected teacher sees its midpoint.
        b.noisy = a.noisy + 1
        pair = self.s._anchor(reader, (a, b), prepared[1])
        self.assertEqual(pair[0].noisy.item(), 1.375)
        for side in (2, 3):
            with self.s.loss(prepared, side) as loss:
                self.assertAlmostEqual(loss.item(), .3 * .875**2, places=6)
                (loss * .5).backward()
        self.assertAlmostEqual(self.model.layer.up.grad.item(), .3 * 2 * .875**2 * 2.5, places=6)
        self.assertEqual(self.model.layer.scale, 2.)


class SliderBackbones(unittest.TestCase):
    """Exercise the real flow backbones with small dimensions and in-memory conditions."""

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(17)

    def run_directions(self, model, block, name, channels, width):
        model.requires_grad_(False).train()
        model.gradient_checkpointing = True
        layer = LoRALinear(getattr(block, name), 2, 2., "cpu", 0.)
        setattr(block, name, layer)
        neutral = torch.randn(1, 4, width)
        img = torch.randn(1, channels, 4, 4)
        samples = [dict(bucket=[64, 64], text=neutral, latents=img, weight=1.,
                        negative=dict(latents=-img))]
        conditions = {"slider_negative": {"text": torch.randn(1, 5, width)},
                      "slider_positive": {"text": torch.randn(1, 6, width)}}
        data = dict(slider_strength=1., slider_steps=1, slider_guidance=1., caption_dropout=0.)
        run = SimpleNamespace(cfg={"data": data, "training": {}}, component=SimpleNamespace(stride=16),
                              parts={"transformer": {"config": {"latent_channels": channels}}},
                              inputs={"samples": samples, "conditions": conditions})
        reader = SimpleNamespace(tensor=lambda row, kind, device: row[kind])
        session = SimpleNamespace(run=run, model=model, device=torch.device("cpu"), keep_caption_lengths=False)
        slider = Slider(session, SimpleNamespace(targets={name: layer}))
        for mode in ("paired", "text"):
            with self.subTest(mode=mode):
                data["slider_mode"] = mode
                layer.zero_grad(set_to_none=True)
                prepared = slider.prepare(reader, [0], torch.Generator().manual_seed(42))
                for side in range(2):
                    with slider.loss(prepared, side) as loss:
                        self.assertTrue(torch.isfinite(loss))
                        (loss * .5).backward()
                self.assertTrue(torch.isfinite(layer.up.grad).all())
                self.assertGreater(layer.up.grad.abs().sum().item(), 0)
                self.assertEqual(layer.scale, 1.)
                self.assertTrue(model.training)

    def test_anima(self):
        from lp_trainer.components.anima.backbone import AnimaDiT
        from tests.test_anima_runtime import SPEC

        model = AnimaDiT(SPEC)
        self.run_directions(model, model.blocks[1].self_attn, "q_proj", SPEC.channels, SPEC.text)

    def test_krea2(self):
        from lp_trainer.components.krea2 import backbone
        from tests.test_krea2_runtime import tiny

        with patch.object(backbone, "_structure", side_effect=tiny), tempfile.TemporaryDirectory() as tmp:
            from safetensors.torch import save_file

            arch = tiny().eval().requires_grad_(False)
            for block in arch.transformer_blocks:
                block.scale_shift_table.normal_(std=.5)
            file = Path(tmp) / "krea.safetensors"
            save_file(arch.state_dict(), file)
            model = backbone.load_dit({"shards": [str(file)]}, "cpu", torch.float32, 1, "native")
            self.run_directions(model, model.transformer_blocks[1].attn, "to_q", 16, 32)


class SliderPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home = root = Path(tmp.name).resolve()
        cls.raw = tomllib.loads(tiny_pipeline(root).read_text(encoding="utf8"))
        (root / "negative").mkdir()
        for i, color in enumerate(("salmon", "orange", "red")):
            Image.new("RGB", (64, 64 + i * 16), color).save(root / f"negative/{i}.webp")

    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.enterContext(redirect_stdout(io.StringIO()))

    def raw_for(self, mode):
        raw = deepcopy(self.raw)
        raw["data"] = dict(slider_mode=mode, slider_strength=1.5, resolution=64)
        if mode == "paired":
            raw["data"].update(slider_positive_dir="data", slider_negative_dir="negative",
                               validation_split=.3, validation_every=1)
        else:
            raw["data"].update(slider_target="sky", slider_positive="clear sky", slider_negative="gray sky")
        raw["training"].update(batch_size=2, optimizer="muon", ema_window=.5, token_bucketing=True)
        raw["runtime"].update(vae_batch_size=2, text_encoder_batch_size=2,
                              ram_cache_mib=16, prefetch_batches=2, cache_dir="cache")
        return raw

    def test_ordinary_records_keep_their_fingerprints(self):
        cfg = config.parse(self.raw, self.home)
        old = deepcopy(cfg)
        old["data"] = {k: v for k, v in old["data"].items() if not k.startswith("slider_")}
        self.assertEqual(settings_digest(old), settings_digest(cfg))
        self.assertEqual(snapshot_defaults(old), cfg)

    def test_reject_ambiguous_and_unsupported(self):
        for mode, changes in (
            ("text", {"slider_negative": "clear sky"}), ("text", {"slider_guidance": 0}),
            ("text", {"slider_target": "  "}), ("text", {"slider_steps": 0}),
            ("text", {"slider_protect": " clear sky "}), ("paired", {"slider_protect_weight": .5}),
            ("paired", {"slider_protect": "blue", "slider_protect_weight": 0.}),
            ("text", {"caption_dropout": .5}), ("text", {"validation_split": .2}),
            ("paired", {"slider_strength": -1}), ("paired", {"slider_negative_dir": "data"}),
            ("paired", {"slider_positive": "wrong mode"}), ("paired", {"directory": "data"}),
        ):
            raw = self.raw_for(mode)
            raw["data"].update(changes)
            with self.subTest(mode=mode, changes=changes), self.assertRaises(UserError):
                config.parse(raw, self.home)
        raw = self.raw_for("paired")
        raw["components"] = {"adapter": "lokr"}
        del raw["lora"]
        with self.assertRaisesRegex(UserError, "仅适用于 LoRA"):
            config.parse(raw, self.home)
        for folder in ("data", "negative"):
            raw = self.raw_for("paired")
            raw["output"]["parent"] = folder + "/sub"
            with self.assertRaisesRegex(UserError, "输入目录"):
                config.parse(raw, self.home)

    def test_nested_pairs_keep_relative_names_and_shared_captions(self):
        raw = self.raw_for("paired")
        raw["data"].update(slider_negative_dir="cool", slider_positive_dir="warm", validation_split=0.)
        for name, height in (("night", 80), ("day", 64)):
            for side, color, ext in (("cool", "blue", "jpg"), ("warm", "orange", "png")):
                folder = self.home / side / name
                folder.mkdir(parents=True)
                Image.new("RGB", (64, height), color).save(folder / ("001." + ext))
        (self.home / "cool/night/001.txt").write_text("city", encoding="utf-8-sig")
        data = config.parse(raw, self.home)["data"]
        pairs = scan(data)
        self.assertEqual([p["prompt"] for p in pairs], ["", "city"])
        for row in pairs:
            self.assertEqual(Path(row["image"]).with_suffix(".jpg").as_posix(), row["negative"]["image"])
            self.assertEqual(row["crop"], row["negative"]["crop"])
            self.assertEqual(row["bucket"], row["negative"]["bucket"])
        check_data(data, {"samples": pairs})
        (self.home / "warm/day/001.txt").write_text("park", encoding="utf8")
        with self.assertRaisesRegex(UserError, "共用描述"):
            check_data(data, {"samples": pairs})
        data["slider_target"] = "scene"
        self.assertEqual([p["prompt"] for p in scan(data)], ["scene", "scene"])
        Image.new("RGB", (64, 64), "salmon").save(self.home / "warm/day/001.jpg")
        with self.assertRaisesRegex(UserError, "同名"):
            scan(data)

    def test_pair_failures_labels_and_modified_source(self):
        raw = self.raw_for("paired")
        raw["data"].update(slider_negative_dir="staged", validation_split=0.)
        staged = self.home / "staged"
        staged.mkdir()
        for i in (1, 0):
            (staged / f"{i}.webp").write_bytes((self.home / f"negative/{i}.webp").read_bytes())
        cfg = config.parse(raw, self.home)
        def read():
            return scan(cfg["data"])
        with self.assertRaisesRegex(UserError, "未配对.*2"):
            read()
        last = staged / "2.png"
        last.write_bytes((self.home / "data/2.png").read_bytes())
        with self.assertRaisesRegex(UserError, "完全相同"):
            read()
        Image.new("RGB", (64, 64), "black").save(last)
        with self.assertRaisesRegex(UserError, "尺寸不同"):
            read()
        Image.new("RGB", (64, 96), "black").save(last)
        last.with_suffix(".txt").write_text("different", encoding="utf8")
        with self.assertRaisesRegex(UserError, "共用描述"):
            read()
        last.with_suffix(".txt").write_text("blue", encoding="utf8")
        manifest = preflight(cfg, verify_files=True).manifest
        check_data(cfg["data"], manifest)
        self.assertEqual([s["prompt"] for s in manifest["samples"]], ["red", "green", "blue"])
        last.with_suffix(".txt").write_text("blue ", encoding="utf8")
        with self.assertRaisesRegex(UserError, "共用描述"):
            check_data(cfg["data"], manifest)
        Image.new("RGB", (64, 96), "white").save(last)
        with self.assertRaisesRegex(UserError, "图片发生变化"):
            check_data(cfg["data"], manifest)

    def fit(self, cfg):
        prepared = prepare(cfg)
        run = reopen(cfg, prepared.directory, prepared.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
            verify_stage(run, "cache-" + kind)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        verify_stage(run, "train")
        return run.directory

    def test_training_resume_recovery_and_export(self):
        for mode in ("paired", "text"):
            with self.subTest(mode=mode):
                raw = self.raw_for(mode)
                cfg = config.parse(raw, self.home)
                out = self.fit(cfg)
                self.assertEqual(read_json(out / "cache/latents/index.json")["items"], 6 if mode == "paired" else 0)
                manifest = read_json(out / "inputs.json")
                if mode == "text":
                    self.assertEqual(manifest["samples"][0]["budget_text"], 8)
                    self.assertEqual(read_json(out / "result.json")["trained_examples"], 16)
                else:
                    self.assertEqual(read_json(out / "result.json")["validation_examples"], 1)
                state = out / "checkpoints/step_00000002"
                raw["resume"] = {"state": str(state)}
                resumed = self.fit(config.parse(raw, self.home))
                self.assertNotEqual(out, resumed)
                raw["data"]["slider_strength"] = 2.
                with self.assertRaises(UserError):
                    preflight(config.parse(raw, self.home))
                final = "checkpoints/step_00000004"
                recovered = self.home / ("recovered-" + mode)
                recover_exports(out / final, recovered)
                for filename in ("trainable", "ema"):
                    first = load_file(out / final / (filename + ".safetensors"))
                    second = load_file(resumed / final / (filename + ".safetensors"))
                    self.assertTrue(all(torch.equal(v, second[k]) for k, v in first.items()))
                for directory in (out, resumed, recovered):
                    for name in ("same", "same-ema"):
                        path = directory / "exports" / (name + ".safetensors")
                        with safe_open(path, framework="pt") as f:
                            self.assertEqual(f.metadata()["network_type"], "lora")
                            self.assertEqual(f.metadata()["lp_slider_mode"], mode)
                            self.assertEqual(f.metadata()["lp_slider_strength"], "1.5")
                            self.assertNotIn(str(self.home), str(f.metadata()))
                            self.assertTrue(any(k.endswith("lora_up.weight") and f.get_tensor(k).any()
                                                for k in f.keys()))
                            self.assertTrue(all(f.get_tensor(k).item() == 4 for k in f.keys() if k.endswith(".alpha")))
                init = deepcopy(self.raw)
                init["resume"] = {"weights": str(out / "exports/same.safetensors")}
                self.assertTrue(preflight(config.parse(init, self.home)).target_count)

    def test_probe_keeps_training_conditions_without_sampling(self):
        from lp_trainer.speed_probe import measure

        for mode in ("text", "paired"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                raw = self.raw_for(mode)
                raw["training"]["gradient_accumulation_steps"] = 2
                raw["data"]["slider_protect"] = "a tree"
                _, report = measure(config.parse(raw, self.home), Path(tmp), lambda *a, **kw: None)
                self.assertEqual(report["work"]["slider_mode"], mode)
                for row in report["results"]:
                    self.assertNotIn("error", row, row)
                    self.assertGreater(row["it_per_sec"], 0)
                self.assertFalse((Path(tmp) / "exports").exists())

    def test_text_limits_count_the_longest_direction(self):
        raw = self.raw_for("text")
        raw["data"]["max_tokens"] = 4
        with self.assertRaisesRegex(UserError, "提示词.*max_tokens"):
            preflight(config.parse(raw, self.home))
        raw["data"]["max_tokens"] = 0
        raw["training"].update(max_batch_tokens=24, dynamic_batch_size=True)
        plan = preflight(config.parse(raw, self.home)).plan
        self.assertEqual((plan.batch_max, plan.batches, plan.total_steps), (1, 2, 4))

    def test_protection_manifest_limits_and_resume(self):
        for mode in ("paired", "text"):
            with self.subTest(mode=mode):
                raw = self.raw_for(mode)
                raw["data"].update(slider_protect="a quiet green forest at sunset", slider_protect_weight=.25)
                cfg = config.parse(raw, self.home)
                out = self.fit(cfg)
                manifest = read_json(out / "inputs.json")
                length = manifest["conditions"]["slider_protect"]["budget_text"]
                self.assertTrue(all(s["budget_text"] >= length for s in manifest["samples"]))
                raw["resume"] = {"state": str(out / "checkpoints/step_00000002")}
                resumed = self.fit(config.parse(raw, self.home))
                p = "checkpoints/step_00000004/trainable.safetensors"
                second = load_file(resumed / p)
                self.assertTrue(all(torch.equal(t, second[k]) for k, t in load_file(out / p).items()))
                raw["data"]["slider_protect"] = "house"
                with self.assertRaises(UserError):
                    preflight(config.parse(raw, self.home))

