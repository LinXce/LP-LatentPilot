"""Precision, regularization and schedule contracts from configuration to saved tensors."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from lp_trainer import config
from lp_trainer.cache import encode
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json
from lp_trainer.identity import settings_digest, snapshot_defaults
from lp_trainer.kernels.registry import allows, reason
from lp_trainer.methods.branch import mask_residual
from lp_trainer.methods.lokr import LoKrLinear
from lp_trainer.methods.lora import LoRALinear
from lp_trainer.methods.weights import export_tensor
from lp_trainer.plan import learning_rate, save_due, training_plan
from lp_trainer.recovery import recover_exports
from lp_trainer.run import prepare, reopen
from tests.fixtures import tiny_pipeline


class ControlTests(unittest.TestCase):
    def test_output_cadences_use_completed_epochs_and_explicit_final_switch(self):
        legacy = dict(save_every=4, save_every_epochs=2)
        for step in range(1, 13):
            due = save_due(legacy, step, step // 3, step % 3 == 0, 12)
            self.assertEqual(due, (step in (4, 6, 8, 12),) * 2)
        cfg = dict(legacy, checkpoint_every=0, checkpoint_every_epochs=1, checkpoint_at_end=False)
        for step in range(1, 13):
            due = save_due(cfg, step, step // 3, step % 3 == 0, 12)
            self.assertEqual(due, (step in (4, 6, 8, 12), step in (3, 6, 9)))
        cfg.update(checkpoint_every=-1, checkpoint_every_epochs=0)
        self.assertEqual(save_due(cfg, 4, 1, False, 12), (True, True))
        self.assertEqual(save_due(cfg, 6, 2, True, 12), (True, False))
        self.assertEqual(save_due(cfg, 12, 4, True, 12), (True, False))

    def test_warmup_hold_decay_and_restarts(self):
        args = dict(learning_rate=1., warmup_steps=2, warmup_start_ratio=.2, hold_steps=2,
                    min_lr_ratio=.2, schedule="polynomial", lr_power=2.)
        rates = [learning_rate(args, step, 8) for step in range(1, 9)]
        for actual, expected in zip(rates, [.6, 1., 1., 1., .65, .4, .25, .2], strict=True):
            self.assertAlmostEqual(actual, expected)
        args.update(warmup_steps=0, warmup_ratio=.25, schedule="cosine_restarts", lr_cycles=2)
        for step, expected in enumerate([.6, 1., 1., 1., .6, 1., .6, .2], 1):
            self.assertAlmostEqual(learning_rate(args, step, 8), expected)
        args.update(batch_size=1, max_epochs=2, max_steps=0, gradient_accumulation_steps=2)
        samples = [{"bucket": [64, 64], "repeats": 8}]
        plan = training_plan(args, samples)
        self.assertEqual((plan.total_steps, plan.warmup_steps), (8, 2))
        with self.assertRaisesRegex(UserError, "lr_cycles"):
            training_plan(dict(args, lr_cycles=3), samples)
        with self.assertRaisesRegex(UserError, "hold_steps"):
            training_plan(dict(args, hold_steps=6), samples)

    def test_masks_share_channels_across_tokens_and_factors(self):
        torch.manual_seed(421)
        mask = mask_residual(torch.ones(4, 5, 3, 32), .5, 0.)
        self.assertTrue(torch.equal(mask, mask[:, :1, :1].expand_as(mask)))
        self.assertEqual(set(mask.unique().tolist()), {0., 2.})
        self.assertFalse(torch.equal(mask[0], mask[1]))
        samples = [mask_residual(torch.ones(3, 4), 0., .5) for _ in range(20)]
        self.assertTrue(all(s.unique().numel() == 1 for s in samples))
        self.assertEqual({s[0, 0].item() for s in samples}, {0., 1.})

    def test_branch_precision_and_checkpoint_rng(self):
        for kind in ("lora", "lokr"):
            for base_type, choice, branch_type in (
                (torch.float32, "bf16", torch.bfloat16),
                (torch.bfloat16, "fp32", torch.float32),
                (torch.bfloat16, "auto", torch.bfloat16),
            ):
                with self.subTest(kind=kind, choice=choice):
                    torch.manual_seed(43)
                    base = nn.Linear(16, 16, bias=False, dtype=base_type)
                    options = dict(rank=2, alpha=3., dropout=.1, rank_dropout=.2, module_dropout=.1)
                    if kind == "lora":
                        layer = LoRALinear(base, device="cpu", precision=choice, **options)
                        nn.init.normal_(layer.up)
                    else:
                        layer = LoKrLinear(base, dict(options, factor=4), "cpu", precision=choice)
                        nn.init.normal_(layer.lokr_w2_a)
                    x = torch.randn(2, 7, 16, dtype=base_type, requires_grad=True)
                    self.assertEqual(layer.prepare_input(x).dtype, branch_type)
                    params = [p for p in layer.parameters() if p.requires_grad]
                    self.assertTrue(all(p.dtype == torch.float32 for p in params))
                    torch.manual_seed(17)
                    output = layer(x)
                    self.assertEqual(output.dtype, base_type)
                    grads = torch.autograd.grad(output.sum(), [x, *params])
                    torch.manual_seed(17)
                    replay = checkpoint(layer, x, use_reentrant=False, preserve_rng_state=True)
                    self.assertTrue(torch.equal(output, replay))
                    for a, b in zip(grads, torch.autograd.grad(replay.sum(), [x, *params]), strict=True):
                        self.assertTrue(torch.equal(a, b))
                    layer.eval()
                    state = torch.get_rng_state()
                    self.assertTrue(torch.equal(layer(x), layer(x)))
                    self.assertTrue(torch.equal(state, torch.get_rng_state()))
                    self.assertFalse(torch.equal(layer(x), base(x)))

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
    def test_cuda_bf16_backbone_and_fp32_branches(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("BF16 required")
        for kind in ("lora", "lokr"):
            base = nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
            opts = dict(rank=4, alpha=8., dropout=0., rank_dropout=.15)
            if kind == "lora":
                layer = LoRALinear(base, device="cuda", precision="fp32", **opts)
                nn.init.normal_(layer.up, std=.1)
                layer.fused_add = True
            else:
                layer = LoKrLinear(base, dict(opts, factor=4), "cuda", precision="fp32")
                nn.init.normal_(layer.lokr_w2_a, std=.1)
            x = torch.randn(2, 11, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            reduced = layer.prepare_input(x)
            self.assertEqual(reduced.dtype, torch.float32)
            result = layer(x, reduced=reduced)
            self.assertEqual(result.dtype, torch.bfloat16)
            result.float().square().mean().backward()
            for p in layer.parameters():
                if p.requires_grad:
                    self.assertEqual(p.grad.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(p.grad).all())
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_kernel_eligibility_and_export_cast(self):
        for kind, kernel in (("lora", "lora_forward"), ("lokr", "lokr_mix")):
            cfg = {"components": {"base_model": "moss_image_base", "adapter": kind},
                   "training": {}, "runtime": {"compute_mode": "fast_int8"}, kind: {}}
            self.assertTrue(allows(cfg, kernel))
            for key in ("module_dropout", "rank_dropout"):
                cfg[kind] = {key: .1}
                self.assertEqual(reason(cfg, kernel), "dropout")
                self.assertFalse(allows(cfg, "ffn_gate"))
            cfg[kind] = {}
            cfg["training"]["adapter_precision"] = "fp32"
            self.assertEqual(reason(cfg, kernel), "adapter_precision")
            self.assertTrue(allows(cfg, "int8_gemm"))
        large = torch.tensor([70_000.])
        self.assertTrue(torch.equal(export_tensor(large, "fp32", "x"), large))
        with self.assertRaisesRegex(UserError, "output.precision=fp16"):
            export_tensor(large, "fp16", "x")


class ControlPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.home = Path(tmp.name).resolve()
        cls.path = tiny_pipeline(cls.home)
        cls.source = cls.path.read_text(encoding="utf8")

    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))
        self.enterContext(redirect_stdout(io.StringIO()))

    def load(self, raw):
        path = self.home / "control.toml"
        path.write_text(raw, encoding="utf8")
        return config.load(path)

    def test_preserve_old_checkpoint_defaults_and_reject_invalid_settings(self):
        cfg = self.load(self.source)
        previous = deepcopy(cfg)
        for k in ("hold_steps", "lr_cycles", "lr_power", "warmup_start_ratio", "adapter_precision"):
            previous["training"].pop(k)
        previous["output"].pop("precision")
        previous["output"].pop("export_ema")
        for k in ("rank_dropout", "module_dropout"):
            previous["lora"].pop(k)
        self.assertEqual(snapshot_defaults(previous), cfg)
        self.assertEqual(settings_digest(previous), settings_digest(cfg))
        cfg["output"].update(precision="fp16", export_ema=False)
        self.assertEqual(settings_digest(previous), settings_digest(cfg))
        cfg["lora"]["module_dropout"] = .1
        self.assertNotEqual(settings_digest(previous), settings_digest(cfg))
        for section, arg in (
            ("training", "warmup_start_ratio=0.2"),
            ("training", "warmup_steps=2\nwarmup_ratio=0.5"),
            ("training", 'schedule="constant"\nhold_steps=1'),
            ("training", 'schedule="linear"\nlr_power=2.0'),
            ("training", 'schedule="cosine"\nlr_cycles=4'),
            ("training", 'adapter_precision="fp16"'),
            ("lora", "rank_dropout=1.0"),
            ("lora", "module_dropout=-0.1"),
            ("output", 'precision="int8"'),
            ("output", 'export_ema="false"'),
            ("output", "export_ema=1"),
        ):
            with self.subTest(arg=arg), self.assertRaises(UserError):
                self.load(self.source.replace(f"[{section}]", f"[{section}]\n{arg}"))
        with self.assertRaisesRegex(UserError, "rank_dropout"):
            self.load(self.source.replace("[lora]\nrank = 4\nalpha = 4",
                                          '[components]\nadapter="lokr"\n[lokr]\nrank=0\nrank_dropout=0.2'))

    def fit(self, cfg):
        prepared = prepare(cfg)
        run = reopen(cfg, prepared.directory, prepared.run_id)
        for kind in ("latents", "text"):
            with run.stage("cache-" + kind):
                self.assertEqual(encode(run, kind), 0)
        with run.stage("train"):
            self.assertEqual(train(run), 0)
        return run.directory

    def test_cpu_training_resume_and_recovery(self):
        for kind, dtype, precision, alpha in (("lora", torch.float16, "fp16", 6.),
                                               ("lokr", torch.float32, "fp32", 2.)):
            with self.subTest(kind=kind):
                options = "rank=4\nalpha=6" if kind == "lora" else "rank=2\nfactor=4\nalpha=0"
                raw = self.source.replace("[lora]\nrank = 4\nalpha = 4",
                                          f'[components]\nadapter="{kind}"\n[{kind}]\n{options}\n'
                                          'rank_dropout=0.2\nmodule_dropout=0.1')
                raw = raw.replace("[output]", f'[output]\nprecision="{precision}"')
                raw = raw.replace("[training]", '[training]\noptimizer="muon"\nadapter_precision="bf16"\n'
                                  'schedule="polynomial"\nlr_power=1.5\nwarmup_ratio=0.25\n'
                                  'warmup_start_ratio=0.2\nhold_steps=1\nema_window=0.5')
                cfg = self.load(raw)
                original = self.fit(cfg)
                state = original / "checkpoints/step_00000004"
                resumed = self.fit({**cfg, "resume": {"state": str(state.with_name("step_00000002")), "weights": ""}})
                recovered = self.home / ("recovered-" + kind)
                recover_exports(state, recovered)
                for name in ("trainable", "ema"):
                    filename = f"{name}.safetensors"
                    first = load_file(state / filename)
                    second = load_file(resumed / "checkpoints" / state.name / filename)
                    self.assertTrue(all(t.dtype == torch.float32 and torch.equal(t, second[k])
                                        for k, t in first.items()))
                for name in ("same", "same-ema"):
                    for suffix, step in (("-step_00000002", 2), ("", 4)):
                        path = Path("exports") / (name + suffix + ".safetensors")
                        self.assertEqual(read_json((original / path).with_suffix(".json"))["precision"], precision)
                        with safe_open(original / path, framework="pt") as f:
                            self.assertEqual(f.metadata()["output_precision"], precision)
                            self.assertEqual(int(f.metadata()["step"]), step)
                            for key in f.keys():
                                tensor = f.get_tensor(key)
                                if key.endswith(".alpha"):
                                    self.assertEqual(tensor.dtype, torch.float32)
                                    self.assertEqual(tensor.item(), alpha)
                                else:
                                    self.assertEqual(tensor.dtype, dtype)
                    first = load_file(original / path)
                    for dest in (resumed, recovered):
                        other = load_file(dest / path)
                        self.assertTrue(all(torch.equal(v, other[k]) for k, v in first.items()))
