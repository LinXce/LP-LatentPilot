"""Native block scaling, gradients and fallbacks without any model download."""

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from lp_trainer.config import parse
from lp_trainer.files import UserError
from lp_trainer.identity import settings_digest, snapshot_defaults, training_identity, verify_identity
from lp_trainer.kernels import nvfp4
from lp_trainer.kernels.registry import describe
from lp_trainer.models.quant import FrozenProjection, rotate_groups


class BackwardSettings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "data").mkdir()
        self.raw = dict(schema_version=1, data={"directory": "data"},
                        components=dict(base_model="moss_image_base", adapter="lora"),
                        training=dict(precision="bf16", optimizer="muon"),
                        runtime=dict(device="cuda", compute_mode="fast_int8", base_storage="int8"))

    def test_backward_is_explicit_and_part_of_resume_identity(self):
        for model in ("moss_image_base", "moss_image_sft"):
            for adapter in ("lora", "lokr"):
                with self.subTest(model=model, adapter=adapter):
                    raw = copy.deepcopy(self.raw)
                    raw["components"].update(base_model=model, adapter=adapter)
                    cfg = parse(raw, self.root)
                    old = copy.deepcopy(cfg)
                    self.assertFalse(old["runtime"].pop("nvfp4_backward"))
                    self.assertEqual(snapshot_defaults(old), cfg)
                    self.assertEqual(settings_digest(cfg), settings_digest(old))
                    self.assertEqual(describe(cfg)["nvfp4_backward"], "disabled")
                    raw["runtime"]["nvfp4_backward"] = True
                    fast = parse(raw, self.root)
                    self.assertEqual(describe(fast)["nvfp4_backward"], "candidate")
                    self.assertNotEqual(settings_digest(cfg), settings_digest(fast))

    def test_resume_hint_only_if_switch_is_the_only_difference(self):
        cfg = parse(self.raw, self.root)
        fast = copy.deepcopy(cfg)
        fast["runtime"]["nvfp4_backward"] = True
        for source, target, value in ((cfg, fast, "false"), (fast, cfg, "true")):
            saved = dict(training_identity(source), data="a" * 64, components={"model": "id"})
            with self.assertRaisesRegex(UserError, "runtime.nvfp4_backward = " + value):
                verify_identity(saved, training_identity(target), preflight=True, cfg=target)
            with patch.dict(target["training"], seed=89):
                with self.assertRaisesRegex(UserError, "settings"):
                    verify_identity(saved, training_identity(target), preflight=True, cfg=target)

    def test_invalid_requests_and_unsupported_hardware(self):
        self.raw["runtime"]["nvfp4_backward"] = True
        for field, override in [
            ("runtime", dict(compute_mode="fast_bf16")),
            ("runtime", dict(compute_mode="deterministic")),
            ("runtime", dict(kernel_mode="legacy")),
            ("runtime", dict(nvfp4_backward=1)),
            ("components", dict(base_model="anima")),
            ("components", dict(base_model="krea2")),
        ]:
            with self.subTest(override=override), patch.dict(self.raw[field], override):
                with self.assertRaisesRegex(UserError, "nvfp4_backward"):
                    parse(self.raw, self.root)
        with self.assertRaisesRegex(UserError, "Blackwell"):
            nvfp4.build(torch.device("cpu"))
        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)):
            with self.assertRaisesRegex(UserError, "Blackwell"):
                nvfp4.build(torch.device("cuda"))
        with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)), \
                patch.object(F, "scaled_mm", None, create=True):
            with self.assertRaisesRegex(UserError, "scaled_mm"):
                nvfp4.build(torch.device("cuda:0"))
        with patch.object(torch.cuda, "get_device_capability", return_value=(12, 0)), \
                patch.object(F, "scaled_mm", create=True), \
                patch.object(nvfp4, "_compile", side_effect=torch.cuda.OutOfMemoryError):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                nvfp4.build(torch.device("cuda:0"))

    def test_layout_constraints(self):
        weight = torch.zeros(128, 256, dtype=torch.int8)
        for w, scale, rotation, expected in [
            (weight, torch.ones(1), 0, True),
            (weight, torch.ones(128), 0, True),
            (weight, torch.ones(1), 256, False),
            (weight, None, 0, False),
            (weight, torch.ones(127), 0, False),
            (weight[:, :-1], torch.ones(1), 0, False),
            (weight.T, torch.ones(1), 0, False),
            (weight.float(), torch.ones(1), 0, False),
        ]:
            layer = FrozenProjection(w, scale=scale, rotation=rotation)
            self.assertEqual(nvfp4._supported(layer), expected)


def decode(operand):
    """Independent scalar-code reference. No runtime pack helpers."""
    data, scales, multiplier = operand
    m, half = data.shape
    values = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                          device=data.device)
    codes = torch.stack((data & 15, data >> 4), dim=-1).long().reshape(m, -1, 16)
    steps = scales.view(torch.float8_e4m3fn).float().view(-1, half // 32, 32, 4, 4)
    steps = steps.permute(0, 3, 2, 1, 4).reshape(-1, half // 8)[:m]
    return (values[codes] * steps[..., None]).flatten(1) * multiplier


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
class NativeBackward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if (torch.version.hip or torch.cuda.get_device_capability()[0] not in (10, 12)
                or not callable(getattr(F, "scaled_mm", None))):
            raise unittest.SkipTest("NVFP4 and PyTorch scaled_mm required")
        cls.device = torch.device("cuda", torch.cuda.current_device())

    def setUp(self):
        from lp_trainer.runtime import training_math

        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(training_math(True))
        self.enterContext(torch.cuda.stream(torch.cuda.Stream(device=self.device)))
        torch.manual_seed(304)
        self.plan = nvfp4.build(self.device)

    def test_peak_all_lanes_tail_stride_and_nonfinite(self):
        # The last vector is outside the first grid traversal.
        x = torch.zeros(4097, 1024, device=self.device, dtype=torch.bfloat16)
        for i, value in enumerate((0., -1.e-34, 1.e-5, -3., 37., 1.e31, -float("inf"), float("nan"))):
            with self.subTest(value=value):
                x[-1, i - 8] = value
                _, _, scale = nvfp4._gradient(x, self.plan.gradient)
                expected = nvfp4._alpha(x.abs().amax())
                torch.testing.assert_close(scale, expected, rtol=2.e-7, atol=0, equal_nan=True)
                x[-1, i - 8] = 0.

    def test_native_product_nibbles_transpose_scales_and_tail(self):
        for rows, n, k, scalar in ((129, 128, 256, False), (4097, 256, 128, True)):
            x = torch.randn(rows, n, dtype=torch.bfloat16, device=self.device)
            w = torch.randint(-128, 128, (n, k), dtype=torch.int8, device=self.device)
            row = torch.rand(1 if scalar else n, 1, device=self.device) * .001
            x[0].zero_()
            x[1, :16].zero_()
            w[:, 3].zero_()
            a = nvfp4._gradient(x, self.plan.gradient)
            b = nvfp4._weight(w, row, nvfp4._alpha(row.max() * 128), self.plan.weight)
            actual = nvfp4._multiply(a, b)
            left, right = decode(a), decode(b)
            self.assertEqual(actual.shape, (rows, k))
            self.assertTrue(torch.equal(actual[0], torch.zeros_like(actual[0])))
            self.assertTrue(torch.equal(actual[:, 3], torch.zeros_like(actual[:, 3])))
            ref = left @ right.T
            self.assertLess(((actual.float() - ref).norm() / ref.norm()).item(), .003)
            self.assertLess(((left - x).norm() / x.float().norm()).item(), .12)
            target = (w * row).T
            self.assertLess(((right - target).norm() / target.norm()).item(), .12)
            zero = nvfp4._gradient(torch.zeros_like(x), self.plan.gradient)
            self.assertEqual(torch.count_nonzero(nvfp4._multiply(zero, b)), 0)

    def test_only_input_gradient_changes_and_uses_current_stream(self):
        from lp_trainer.models import cuda_ops

        n, k = 256, 3072
        codes = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=self.device)
        row = torch.rand(n, 1, device=self.device) * .001
        base = FrozenProjection(codes, scale=row, rotation=256)
        original = codes.clone()
        base.kernels = {}
        x = torch.randn(1, 129, k, dtype=torch.bfloat16, device=self.device, requires_grad=True)
        forward = base(x)
        model = SimpleNamespace(layers=[SimpleNamespace(proj=base)])
        self.assertEqual(self.plan.bind(model), 1)
        actual = base(x)
        torch.testing.assert_close(actual, forward, rtol=0, atol=0)
        dy = torch.randn(1, n, 129, dtype=x.dtype, device=self.device).transpose(1, 2)
        dx, = torch.autograd.grad(actual, x, dy)
        a = nvfp4._gradient(dy.reshape(-1, n).contiguous(), self.plan.gradient)
        b = nvfp4._weight(codes, row, base.nvfp4_alpha, self.plan.weight)
        target = rotate_groups(nvfp4._multiply(a, b), 256)
        torch.testing.assert_close(dx, target.view_as(dx), rtol=0, atol=0)
        self.assertEqual(self.plan.summary()["used"], 1)
        short = dy[:, :64]
        out = cuda_ops.int8_product(short, base, True)
        with patch.object(base, "nvfp4_plan", None):
            ref = cuda_ops.int8_product(short, base, True)
        self.assertTrue(torch.equal(out, ref))
        self.assertTrue(torch.equal(original, base.weight))
        self.assertEqual(self.plan.summary()["fallbacks"], {"rows": 1})
        base.eval()
        self.assertIsNone(self.plan.input_gradient(dy, base))
        self.assertEqual(self.plan.summary()["fallbacks"]["layout"], 1)
