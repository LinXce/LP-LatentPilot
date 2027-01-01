"""Optimizer-specific state layouts, defaults, paging and exact continuation."""

import io
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from lp_trainer import checkpoint, config
from lp_trainer.cache import encode
from lp_trainer.core import train
from lp_trainer.doctor import diagnose
from lp_trainer.files import UserError, read_json, sha256, write_json
from lp_trainer.identity import settings_digest, snapshot_defaults
from lp_trainer.offload import PagedUpdates
from lp_trainer.optimization import make_optimizer
from lp_trainer.optimizer_spec import EIGHT_BIT, buffer_bytes, slot_layout
from lp_trainer.optimizer_state import pack_optimizer, restore_optimizer
from lp_trainer.run import prepare
from tests.fixtures import DIT, tiny_pipeline

NEW = (*EIGHT_BIT, "adafactor", "prodigy")


def options(kind, **extra):
    return {"optimizer": kind, "learning_rate": 1. if kind == "prodigy" else .001,
            "weight_decay": .01, **extra}


class OptimizerTests(unittest.TestCase):
    def test_invalid_options_and_missing_dependency_fail_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            (base / "data").mkdir()
            raw = {"schema_version": 1, "data": {"directory": "data"}, "runtime": {"device": "cpu"}}
            for kind, args, field in (
                ("adafactor", dict(beta1=.8), "beta1"),
                ("lion8bit", dict(eps=1e-6), "eps"),
                ("adamw8bit", dict(momentum=.1), "momentum"),
                ("adamw", dict(prodigy_d_coef=2.), "prodigy_d_coef"),
                ("prodigy", dict(adafactor_clip_threshold=.5), "adafactor_clip_threshold"),
                ("adafactor", dict(adafactor_clip_threshold=0.), "adafactor_clip_threshold"),
                ("prodigy", dict(prodigy_d_coef=float("nan")), "prodigy_d_coef"),
            ):
                with self.subTest(kind=kind, field=field), self.assertRaisesRegex(UserError, field):
                    config.parse(dict(raw, training={"optimizer": kind, **args}), base)
            with patch("lp_trainer.optimizer_spec.metadata.version", side_effect=PackageNotFoundError):
                for kind in EIGHT_BIT:
                    with self.assertRaisesRegex(UserError, "bitsandbytes"):
                        config.parse(dict(raw, training=options(kind)), base)
                config.parse(dict(raw, training=options("lion")), base)
            with patch("lp_trainer.doctor.bnb_version", return_value=None):
                report = diagnose()
                self.assertTrue(any("AdamW8bit" in warning for warning in report["warnings"]))
                self.assertFalse(any("bitsandbytes" in error for error in report["errors"]))
            previous = config.parse(dict(raw, training=options("adamw")), base)
            digest = settings_digest(previous)
            for field in tuple(previous["training"]):
                if field.startswith(("prodigy_", "adafactor_")):
                    del previous["training"][field]
            self.assertEqual(settings_digest(previous), digest)
            self.assertEqual(settings_digest(snapshot_defaults(previous)), digest)

    def test_8bit_threshold_partial_blocks_and_adafactor_shapes(self):
        for n, expected in ((4095, 4095 * 4), (4096, 4096 + 64), (4097, 4097 + 68)):
            for kind, count in (("adamw8bit", 2), ("lion8bit", 1)):
                self.assertEqual(buffer_bytes(kind, n, [(1, n)]), count * expected)
        slots = slot_layout("adafactor", (9, 19))
        self.assertEqual(slots["exp_avg_sq_row"], ("F32", (9,)))
        self.assertEqual(slots["exp_avg_sq_col"], ("F32", (19,)))
        self.assertEqual(slot_layout("adafactor", (11,))["exp_avg_sq"], ("F32", (11,)))

    def test_prodigy_reference_with_warmup_and_zero_lr(self):
        # Golden CPU values from prodigyopt 1.1.2 with decoupled weight decay,
        # bias correction, safeguard_warmup, d_coef=1.2 and a three-step warmup.
        p = torch.nn.Parameter(torch.tensor([[0., .1], [.3, 0.]]))
        opt = make_optimizer([p], options("prodigy", prodigy_d_coef=1.2))
        for k in range(14):
            opt.param_groups[0]["lr"] = min(1., (k + 1) / 3)
            p.grad = torch.tensor([[.5, -.25], [.75, -1.]])
            opt.step()
        expected = torch.tensor([[-1.2999995306017809e-05, .10001298040151596],
                                 [.299986869096756, 1.300000076298602e-05]])
        torch.testing.assert_close(p, expected, atol=1e-10, rtol=1e-7)
        self.assertAlmostEqual(opt.progress["d"], 1.054292558431645e-6, delta=1e-12)
        prior = dict(opt.progress)
        opt.param_groups[0]["lr"] = 0.
        opt.step()
        self.assertEqual(opt.progress, prior)

    def test_paged_updates_match_resident_across_groups_and_resume(self):
        self.compare_paging(torch.device("cpu"))

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
    def test_cuda_paged_updates_match_resident_across_groups_and_resume(self):
        self.compare_paging(torch.device("cuda"))

    def compare_paging(self, device):
        devices = [torch.cuda.current_device()] if device.type == "cuda" else []
        for kind in NEW:
            with self.subTest(kind=kind), torch.random.fork_rng(devices=devices):
                torch.manual_seed(128)
                a = [torch.nn.Parameter(torch.randn(n, 64, device=device)) for n in (32, 64, 65)]
                b = [torch.nn.Parameter(p.detach().clone()) for p in a]

                def build(params, name=kind):
                    groups = [{"params": params[:1]}, {"params": params[1:], "lr": .7 * options(name)["learning_rate"]}]
                    return make_optimizer(groups, options(name))

                pager = PagedUpdates(None, pin=False)
                regular, paged = build(a), build(b)
                for step in range(1, 5):
                    grads = [torch.randn_like(p) for p in a]
                    for p, grad in zip(a, grads, strict=True):
                        p.grad = grad.clone()
                    torch.nn.utils.clip_grad_norm_(a, .7)
                    regular.step()
                    with pager.capture(b) as saved:
                        sum((p * g).sum() for p, g in zip(b, grads, strict=True)).backward()
                    pager.step(paged, b, saved, .7)
                    for p, other in zip(a, b, strict=True):
                        self.assertTrue(torch.equal(p, other))
                    if step == 2:
                        state = {"optimizer_name": kind, "step": step}
                        params = dict(zip("abc", b, strict=True))
                        slots = pack_optimizer(paged, params, state)
                        paged = build(b)
                        restore_optimizer(paged, params, state, slots, parked=True)
                        if kind in EIGHT_BIT:
                            self.assertIs(paged.state[b[1]]["qmap1"], paged.state[b[2]]["qmap1"])
                            self.assertEqual(paged.state[b[0]]["state1"].dtype, torch.float32)
                            self.assertEqual(paged.state[b[1]]["state1"].dtype, torch.uint8)


class OptimizerResumeTests(unittest.TestCase):
    def test_exact_replay_and_corrupt_checkpoint_rejection(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            # Include both FP32 and 8-bit buffers in the same LoRA.
            with patch.dict(DIT, dim=128, num_heads=8, ffn_dim=256):
                raw = tomllib.loads(tiny_pipeline(root).read_text(encoding="utf8"))
            raw["training"].update(ema_window=.4, schedule="cosine", warmup_steps=1)
            raw["lora"].update(rank=16, up_lr_ratio=1.25)

            def launch(kind, mid=None):
                cfg = config.parse(dict(raw, resume={"state": str(mid)}), root) if mid else config.parse(
                    dict(raw, training=dict(raw["training"], optimizer=kind)), root)
                self.assertEqual(cfg["training"]["optimizer"], kind)
                run = prepare(cfg)
                for stage in ("latents", "text"):
                    with run.stage("cache-" + stage):
                        self.assertEqual(encode(run, stage), 0)
                with run.stage("train"):
                    self.assertEqual(train(run), 0)
                return run

            for kind in NEW:
                with self.subTest(kind=kind):
                    first = launch(kind)
                    mid = first.directory / "checkpoints/step_00000002"
                    second = launch(kind, mid)
                    self.assertNotEqual(first.directory, second.directory)
                    final = "checkpoints/step_00000004/"
                    slot = f"optimizer/{kind}.safetensors"
                    for path in (slot, "trainable.safetensors", "rng/streams.safetensors", "ema.safetensors"):
                        a, b = (load_file(run.directory / final / path) for run in (first, second))
                        self.assertEqual(a.keys(), b.keys())
                        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
                    slots = load_file(mid / slot)
                    size = sum(v.nbytes for k, v in slots.items() if not k.endswith(".step"))
                    self.assertEqual(first.resources["optimizer_bytes"], size)
                    if kind in EIGHT_BIT:
                        key = next(k for k in slots if k.endswith(".absmax1"))
                        slots[key] = slots[key][:-1].clone()
                    elif kind == "adafactor":
                        key = next(k for k in slots if k.endswith(".exp_avg_sq_col"))
                        slots[key] = slots[key].half()
                    else:
                        body = read_json(mid / "state.json")
                        body["prodigy"]["updates"] = body["step"] + 1
                        write_json(mid / "state.json", body)
                        slot = "state.json"
                    if slot != "state.json":
                        save_file(slots, mid / slot)
                    # Recompute the outer digest so this exercises the slot and estimator checks.
                    manifest = read_json(mid / "manifest.json")
                    manifest["files"][slot] = dict(size=(mid / slot).stat().st_size, sha256=sha256(mid / slot))
                    write_json(mid / "manifest.json", manifest)
                    with self.assertRaisesRegex(UserError, "优化器|形状|精度|Prodigy"):
                        checkpoint.inspect_state(mid)
