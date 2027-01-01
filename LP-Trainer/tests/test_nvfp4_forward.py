"""Compensated projection validation. No optimizer, training run or model files."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from lp_trainer.config import parse
from lp_trainer.files import UserError
from lp_trainer.identity import settings_digest, snapshot_defaults, training_identity, verify_identity
from lp_trainer.kernels import nvfp4_forward as native
from lp_trainer.kernels.hardware import nvfp4_forward
from lp_trainer.kernels.registry import candidates, describe
from lp_trainer.models.cuda_ops import share_input
from lp_trainer.models.nvfp4_pack import diagnostic, encode, global_scale
from lp_trainer.models.nvfp4_storage import PackedProjection, enable_fast_decode, swizzle, unpack_scales


class ForwardSettings(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path = Path(home.name)
        (self.path / "data").mkdir()
        self.raw = dict(schema_version=1, data=dict(directory="data"), training=dict(precision="bf16"),
                        runtime=dict(device="cuda", compute_mode="fast_bf16"))

    def test_all_families_opt_in_and_restore(self):
        for model in ("moss_image_base", "moss_image_sft", "anima", "krea2"):
            for adapter in ("lora", "lokr"):
                with self.subTest(model=model, adapter=adapter):
                    raw = dict(self.raw, components=dict(base_model=model, adapter=adapter))
                    default = parse(raw, self.path)
                    old = copy.deepcopy(default)
                    self.assertFalse(old["runtime"].pop("nvfp4_forward"))
                    self.assertEqual(snapshot_defaults(old), default)
                    self.assertEqual(settings_digest(default), settings_digest(old))
                    self.assertEqual(describe(default)["nvfp4_forward"], "disabled")
                    raw["runtime"] = dict(raw["runtime"], nvfp4_forward=True)
                    fast = parse(raw, self.path)
                    self.assertNotEqual(settings_digest(default), settings_digest(fast))
                    self.assertEqual(describe(fast)["nvfp4_forward"], "candidate")
                    self.assertNotEqual(describe(fast)["nvfp4_backward"], "candidate")
                    for source, dest, need in ((default, fast, "false"), (fast, default, "true")):
                        saved = dict(training_identity(source), data="a" * 64, components={"model": "id"})
                        with self.assertRaisesRegex(UserError, f"runtime.nvfp4_forward = {need}"):
                            verify_identity(saved, training_identity(dest), preflight=True, cfg=dest)

    def test_hardware_sources_and_conflicts(self):
        cfg = dict(runtime=dict(self.raw["runtime"], nvfp4_forward=True), training={})
        mixed = {"projection_formats": {"NVFP4": 1, "FP8 E4M3": 2}}
        for cap in ((8, 0), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1), (13, 0)):
            expected = "candidate" if cap in ((12, 0), (12, 1)) else "device"
            self.assertEqual(candidates(cfg, mixed, capability=cap)["nvfp4_forward"], expected)
        self.assertEqual(candidates(cfg, {"projection_formats": {"INT8": 1}})["nvfp4_forward"], "no_nvfp4")
        for override in (dict(compute_mode="fast_int8"), dict(compute_mode="deterministic"),
                         dict(kernel_mode="legacy"), dict(device="cpu")):
            with self.assertRaises(ValueError):
                parse({**self.raw, "runtime": {**cfg["runtime"], **override}}, self.path)
        with self.assertRaises(UserError):
            native.enable(None, torch.device("cpu"), print)

    def test_bounded_intermediate(self):
        self.assertFalse(native.worthwhile(512, 3072, 3072))
        self.assertFalse(native.worthwhile(768, 6144, 1536))
        self.assertFalse(native.worthwhile(4217, 1024, 2048))
        self.assertTrue(native.worthwhile(1024, 6144, 1536))
        self.assertTrue(native.worthwhile(512, 8192, 2048))
        self.assertTrue(native.worthwhile(4217, 3072, 3072))
        for n in (128, 256, 3072, 8192, 16384, 65536):
            m = native.chunk_rows(n)
            self.assertEqual(m % 128, 0)
            self.assertLessEqual(m, 16384)
            for k in (128, 320, 3072, 8192, 16384):
                self.assertLessEqual((m*k*9//8) + (n*k//16) + 4*m, 2*n*k)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1", "explicit CUDA opt-in")
class NativeCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or not nvfp4_forward(torch.cuda.get_device_capability()):
            raise unittest.SkipTest("SM 12.0 or 12.1 needed")
        cls.device = torch.device("cuda", 0)

    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[0]))
        torch.manual_seed(436)

    @staticmethod
    def record(event, **data):
        pass

    def layer(self, n=384, k=320, host=False):
        w = torch.randn(n, k).bfloat16()
        a = global_scale([w], "test")
        c, scale = encode(w, a)
        layer = PackedProjection(c, block_scale=swizzle(scale).view(torch.float8_e4m3fn),
                                 tensor_scale=a, dtype=torch.bfloat16)
        if not host:
            layer.to(self.device)
        self.assertTrue(enable_fast_decode(layer, self.device, self.record))
        return layer

    def test_activation_error_and_finite_handling(self):
        pack, _ = native._compile(self.device)
        for k in (128, 320, 2048, 3072, 8192):
            x = torch.randn(257, k, device=self.device).bfloat16()
            x[0].zero_()
            x[3, ::128] *= 50
            x[4].mul_(1.e-18)
            x[5, 0], x[6, 0] = float("nan"), float("inf")
            codes, scales, factor = native.encode(pack, x)
            self.assertTrue(torch.isnan(factor[5]))
            self.assertTrue(torch.isinf(factor[6]))
            parts = []
            for v, sf in zip(codes, scales, strict=True):
                blocks = unpack_scales(sf.view(-1, k//16))[:257].view(torch.float8_e4m3fn)
                parts.append(diagnostic(v, blocks, factor[:, None]))
            self.assertFalse((parts[0][0] + parts[1][0]).count_nonzero().item())
            source = x[7:].float()
            single = (parts[0][7:] - source).norm()
            error = ((parts[0][7:] + parts[1][7:]) - source).norm()
            self.assertLess(error.item(), single.item() * .14)
            self.assertLess(error.item(), source.norm().item() * .012)

    def test_sliced_product_and_unmodified_dx_adapter_and_sampling(self):
        for n, k, host in ((1536, 6144, False), (8192, 2048, True), (3072, 3072, True)):
            with self.subTest(n=n, k=k):
                layer = self.layer(n, k, host)
                rng = torch.cuda.get_rng_state()
                plan = native.enable(layer, self.device, self.record)
                self.assertTrue(torch.equal(torch.cuda.get_rng_state(), rng))
                x = torch.randn(3, 1031, k, device=self.device, dtype=torch.bfloat16, requires_grad=True)
                a = torch.randn(32, k, device=self.device, dtype=x.dtype, requires_grad=True)
                b = torch.randn(n, 32, device=self.device, dtype=x.dtype, requires_grad=True)
                ref_weight = layer.matrix(self.device, x.dtype)
                ref = x @ ref_weight.T
                with patch.object(layer, "matrix", side_effect=AssertionError("dense forward")):
                    actual = layer(x)
                self.assertLess((actual.float()-ref.float()).norm().item(), ref.float().norm().item() * .014)
                dy = torch.randn_like(actual)
                def grads(y):
                    return torch.autograd.grad(y + 4 * ((x @ a.T) @ b.T), (x, a, b), dy)
                for observed, expected in zip(grads(actual), grads(ref), strict=True):
                    self.assertTrue(torch.equal(observed, expected))
                with torch.no_grad():
                    self.assertTrue(torch.equal(layer(x), ref))
                layer.eval()
                self.assertTrue(torch.equal(layer(x), ref))
                self.assertEqual(plan.used, 1)
                self.assertEqual(plan.chunks, (3093 + native.chunk_rows(n) - 1) // native.chunk_rows(n))

    def test_input_lifetime_and_unsupported_views(self):
        model = torch.nn.ModuleList(self.layer(n=2048,k=2048) for _ in range(3))
        plan = native.enable(model, self.device, self.record)
        x = torch.randn(2049, 2048, device=self.device, dtype=torch.bfloat16)
        with share_input(x):
            a, b, c = [layer(x) for layer in model]
            self.assertEqual(plan.shared, 2)
            x.mul_(2)
            self.assertTrue(torch.equal(model[0](x), a * 2))
            self.assertEqual(plan.shared, 2)
        model[0](x)
        self.assertEqual(plan.shared, 2)
        shifted = x.new_zeros((x.numel()+1,))[1:].view_as(x)
        for v in (x[:127], x.T.contiguous().T, shifted):
            self.assertTrue(torch.equal(model[0](v), v @ model[0].matrix(self.device, x.dtype).T))
        self.assertEqual(plan.summary()["fallbacks"], {"rows": 1, "layout": 2})
        self.assertEqual((b.shape, c.shape), (a.shape, a.shape))
        # Outside the single-chunk budget, keep only one slice in flight.
        larger = x.repeat(2, 1)
        with share_input(larger):
            for layer in model:
                layer(larger)
        self.assertEqual(plan.shared, 2)
