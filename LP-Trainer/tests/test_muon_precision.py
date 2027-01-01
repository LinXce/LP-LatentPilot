"""Muon storage is independent of the calculation, grouping and checkpoint paths."""

import copy
import io
import math
import os
import tempfile
import tomllib
import unittest
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from lp_trainer import checkpoint, config
from lp_trainer.cache import encode
from lp_trainer.core import train
from lp_trainer.files import UserError, read_json, sha256, write_json
from lp_trainer.identity import settings_digest, snapshot_defaults
from lp_trainer.kernels import muon_update
from lp_trainer.muon_precision import dequantize, quantize
from lp_trainer.offload import PagedUpdates
from lp_trainer.optimization import make_optimizer
from lp_trainer.optimizer_spec import MUON_DEFAULTS, buffer_bytes, slot_layout
from lp_trainer.optimizer_state import pack_optimizer, restore_optimizer
from lp_trainer.run import prepare
from lp_trainer.runtime import training_math
from tests.fixtures import tiny_pipeline

MODES = tuple(product(("fp32", "int8"), ("bf16", "fp32")))
MOMENTUM = "muon_momentum_precision"
ORTHO = "muon_orthogonalization_precision"


def settings(storage, compute, **kw):
    return dict(optimizer="muon", muon_momentum_precision=storage, muon_orthogonalization_precision=compute,
                weight_decay=.01, learning_rate=.001, **kw)


class MuonPrecisionTests(unittest.TestCase):
    def test_each_matrix_has_its_own_blocks_and_exact_zero(self):
        # The last value has its own scale. It cannot round the first
        # block, or the start of the next flattened matrix, to zero.
        cases = [1, 31, 32, 33, 63, 64, 65, 257]
        rng = torch.Generator().manual_seed(263)
        for n in cases:
            values = torch.randn((3, 1, n), generator=rng)
            values[0].zero_()
            values[1, 0, -1] = -1e6
            values[2] *= 1e-5
            codes, scales = quantize(values)
            self.assertEqual(codes.shape, values.shape)
            self.assertEqual(codes.dtype, torch.int8)
            self.assertEqual(scales.shape, (3, math.ceil(n / 32)))
            self.assertEqual(scales.dtype, torch.float32)
            decoded = dequantize(codes, scales)
            self.assertTrue(torch.equal(decoded[0], values[0]))
            self.assertEqual(codes[1, 0, -1].item(), -127)
            self.assertGreaterEqual(codes.min().item(), -127)
            for i in range(scales.size(1)):
                cut = slice(i * 32, i * 32 + 32)
                peak = values[:, 0, cut].abs().amax(-1)
                torch.testing.assert_close(scales[:, i], peak / 127, rtol=2e-7, atol=0)
                diff = (decoded[:, 0, cut] - values[:, 0, cut]).abs().amax(-1)
                self.assertTrue((diff <= scales[:, i] * .5001).all())
            expected = n + 4 * math.ceil(n / 32)
            args = settings("int8", "bf16")
            self.assertEqual(buffer_bytes("muon", n, [(1, n)], args), expected)
            self.assertEqual(slot_layout("muon", (1, n), args)["momentum_scale"], ("F32", (math.ceil(n / 32),)))

    def test_old_defaults_hash_and_explicit_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "data").mkdir()
            raw = dict(schema_version=1, data=dict(directory="data"), runtime=dict(device="cpu"))
            original = config.parse(dict(raw, training={"optimizer": "muon"}), root)
            old = copy.deepcopy(original)
            for key, default in MUON_DEFAULTS.items():
                self.assertEqual(old["training"].pop(key), default)
            self.assertEqual(snapshot_defaults(old), original)
            self.assertEqual(settings_digest(old), settings_digest(original))
            digests = {settings_digest(config.parse(dict(raw, training=settings(*pair)), root)) for pair in MODES}
            self.assertEqual(len(digests), 4)
            for k, value, opt in ((MOMENTUM, "bf16", "muon"), (ORTHO, "int8", "muon"),
                                  (MOMENTUM, "int8", "adamw"), (ORTHO, "fp32", "lion")):
                with self.subTest(option=k, value=value), self.assertRaisesRegex(UserError, k):
                    config.parse(dict(raw, training={"optimizer": opt, k: value}), root)

    def test_first_direction_uses_unrounded_momentum_and_fp32_is_not_bf16(self):
        rng = torch.Generator().manual_seed(148)
        grad = torch.randn((32, 64), generator=rng)
        results = {}
        for storage, compute in MODES:
            p = torch.zeros_like(grad)
            p.grad = grad
            opt = make_optimizer([p], settings(storage, compute))
            opt.step()
            results[storage, compute] = p
            self.assertEqual(opt.state[p]["momentum_buffer"].dtype,
                             torch.int8 if storage == "int8" else torch.float32)
        for dtype in ("bf16", "fp32"):
            self.assertTrue(torch.equal(results["fp32", dtype], results["int8", dtype]))
        self.assertFalse(torch.equal(results["fp32", "bf16"], results["fp32", "fp32"]))
        # Reference computed directly from the FP32 gradient without autocast.
        x = grad.lerp(torch.zeros_like(grad).lerp(grad, .05), .95)
        x.div_(x.norm())
        for _ in range(5):
            g = x @ x.T
            x = torch.addmm(x, torch.addmm(g, g, g, beta=-4.775, alpha=2.0315), x, beta=3.4445)
        torch.testing.assert_close(results["fp32", "fp32"], -.001 * .2 * 8 * x, atol=1e-8, rtol=1e-5)
        prior = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high")
            p = torch.zeros_like(grad)
            p.grad = grad
            with torch.autocast("cpu", dtype=torch.bfloat16):
                make_optimizer([p], settings("int8", "fp32")).step()
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
            self.assertTrue(torch.equal(p, results["int8", "fp32"]))
        finally:
            torch.set_float32_matmul_precision(prior)

    def test_unbatched_and_state_dict_preserve_codes(self):
        for storage, compute in MODES:
            args = settings(storage, compute, muon_batch=False, nesterov=False)
            pair = [torch.zeros((5, 7)) for _ in range(2)]
            opt = make_optimizer(pair, args)
            for p in pair:
                p.grad = torch.arange(35).reshape_as(p).float()
            opt.step()
            slots = opt.state[pair[0]]
            copied = make_optimizer(pair, args)
            copied.load_state_dict(copy.deepcopy(opt.state_dict()))
            for key, value in slots.items():
                other = copied.state[pair[0]][key]
                self.assertEqual(other.dtype, value.dtype)
                self.assertTrue(torch.equal(value, other))
            self.assertEqual("momentum_scale" in slots, storage == "int8")
            self.assertIsNone(getattr(copied, "kernel_plan", None))

    def test_invalid_signed_codes_and_scales_cannot_be_restored(self):
        p = torch.ones((3, 11))
        p.grad = torch.ones_like(p)
        params = {"x": p}
        args = settings("int8", "bf16")
        state = {"optimizer_name": "muon", "step": 1}
        optimizer = make_optimizer([p], args)
        optimizer.step()
        for name, value in (("momentum_scale", -1.), ("momentum_scale", float("nan")),
                            ("momentum_buffer", -128)):
            slots = pack_optimizer(optimizer, params, state)
            slots["x." + name] = slots["x." + name].clone()
            slots["x." + name].view(-1)[0] = value
            with self.subTest(slot=name, value=value), self.assertRaisesRegex(UserError, name):
                restore_optimizer(make_optimizer([p], args), params, state, slots, parked=False)

    def test_paged_cpu_matches_resident_across_groups(self):
        self.compare(torch.device("cpu"))

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                         and not torch.version.hip and torch.cuda.get_device_capability()[0] >= 8, "CUDA SM80+ opt-in")
    def test_cuda_fused_paged_odd_tail_and_checkpoint_match_fallback(self):
        self.compare(torch.device("cuda:0"))

    def compare(self, device):
        cuda = device.type == "cuda"
        for pair in MODES:
            with self.subTest(pair=pair), training_math(cuda):
                rng = torch.Generator(device=device).manual_seed(1234)
                shapes = [(1, 1), (3, 11), (65, 32), (32, 63)] + [(32, 32)] * 17
                a = [torch.nn.Parameter(torch.randn(s, generator=rng, device=device)) for s in shapes]
                b = [torch.nn.Parameter(p.detach().clone()) for p in a]
                args = settings(*pair)
                plan = muon_update.build(device, self.fail, auto=False, options=args) if cuda else None
                if cuda:
                    self.assertIsNotNone(plan)

                def build(params, options=args):
                    return make_optimizer([{"params": params[:3]}, {"params": params[3:], "lr": .0005}], options)

                resident, paged = build(a), build(b)
                pager = PagedUpdates(None, pin=False)
                paged.kernel_plan = plan
                for step in range(1, 5):
                    grads = [torch.randn(p.shape, device=device, generator=rng) for p in a]
                    for p, grad in zip(a, grads, strict=True):
                        p.grad = grad.clone()
                    torch.nn.utils.clip_grad_norm_(a, .7)
                    resident.step()
                    with pager.capture(b) as saved:
                        sum((p * g).sum() for p, g in zip(b, grads, strict=True)).backward()
                    pager.step(paged, b, saved, .7)
                    for p, q in zip(a, b, strict=True):
                        self.assertTrue(torch.equal(p, q))
                        for key, value in resident.state[p].items():
                            self.assertEqual(paged.state[q][key].device.type, "cpu")
                            self.assertTrue(torch.equal(value.cpu(), paged.state[q][key]))
                    if step == 2:
                        params = {str(i): p for i, p in enumerate(b)}
                        state = {"optimizer_name": "muon", "step": step}
                        slots = pack_optimizer(paged, params, state)
                        paged = build(b)
                        paged.kernel_plan = plan
                        restore_optimizer(paged, params, state, slots, parked=True)
                if cuda:
                    self.assertGreater(plan.summary()["used"], 0)
                    self.assertFalse(plan.summary()["fallbacks"])


class MuonResumeTests(unittest.TestCase):
    def test_exact_continuation_implicit_modes_and_mismatched_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp).resolve()
            raw = tomllib.loads(tiny_pipeline(root).read_text(encoding="utf8"))
            raw["training"].update(ema_window=.4)
            raw["lora"].update(rank=3, up_lr_ratio=1.25)

            def launch(cfg):
                run = prepare(cfg)
                for stage in ("latents", "text"):
                    with run.stage("cache-" + stage):
                        self.assertEqual(encode(run, stage), 0)
                with run.stage("train"):
                    self.assertEqual(train(run), 0)
                return run

            for storage, compute in MODES:
                with self.subTest(storage=storage, compute=compute):
                    values = settings(storage, compute)
                    first = launch(config.parse(dict(raw, training=raw["training"] | values), root))
                    mid = first.directory / "checkpoints/step_00000002"
                    state = checkpoint.inspect_state(mid)
                    self.assertEqual(state["optimizer"].get(MOMENTUM, "fp32"), storage)
                    self.assertEqual(state["optimizer"].get(ORTHO, "bf16"), compute)
                    resume = dict(raw, resume={"state": str(mid)},
                                  training=dict(raw["training"], learning_rate=values["learning_rate"]))
                    cfg = config.parse(resume, root)
                    self.assertEqual(cfg["training"][MOMENTUM], storage)
                    self.assertEqual(cfg["training"][ORTHO], compute)
                    second = launch(cfg)
                    for name in ("trainable", "optimizer/muon", "ema", "rng/streams"):
                        f = "checkpoints/step_00000004/" + name + ".safetensors"
                        a, b = (load_file(run.directory / f) for run in (first, second))
                        self.assertEqual(a.keys(), b.keys())
                        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
                    for key, other in ((MOMENTUM, "fp32" if storage == "int8" else "int8"),
                                       (ORTHO, "bf16" if compute == "fp32" else "fp32")):
                        with self.assertRaisesRegex(UserError, key):
                            config.parse(dict(resume, training=values | {key: other}), root)
                    slot = "optimizer/muon.safetensors"
                    slots = load_file(mid / slot)
                    self.assertEqual(first.resources["optimizer_bytes"], sum(t.nbytes for t in slots.values()))
                    if storage == "int8":
                        key = next(k for k in slots if k.endswith(".momentum_scale"))
                        slots[key] = slots[key][:-1]
                        save_file(slots, mid / slot)
                        manifest = read_json(mid / "manifest.json")
                        manifest["files"][slot] = dict(size=(mid / slot).stat().st_size, sha256=sha256(mid / slot))
                        write_json(mid / "manifest.json", manifest)
                        with self.assertRaisesRegex(UserError, "形状|精度"):
                            checkpoint.inspect_state(mid)
