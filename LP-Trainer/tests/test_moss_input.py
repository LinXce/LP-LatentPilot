import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from lp_trainer.kernels import moss_input
from lp_trainer.models import cuda_ops, int8_kernels
from lp_trainer.models.moss import Norm
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


class InputGuards(unittest.TestCase):
    def test_no_runtime_or_unaligned_cpu(self):
        plan = moss_input.Plan(None)
        self.assertIsNone(plan.apply(None, None, None, 0, None))
        self.assertEqual(plan.summary()["fallbacks"], {"compiler": 1})
        self.assertFalse(moss_input._supported(torch.empty(1), None, None, 0))

    def test_mismatch_disables_only_input_fusion_and_oom_propagates(self):
        block = SimpleNamespace()
        model = SimpleNamespace(layers=[block])
        events = []
        with patch.object(moss_input, "_compile", return_value=object()), \
                patch.object(moss_input, "_matches", return_value=False):
            plan = moss_input.enable(model, "cuda", lambda name, **kw: events.append(name))
        self.assertEqual(events, ["warning"])
        self.assertIs(block.input_plan, plan)
        self.assertIsNone(plan.apply(None, None, None, 0, None))
        self.assertEqual(plan.summary()["fallbacks"], {"mismatch": 1})
        with patch.object(moss_input, "_compile", side_effect=torch.cuda.OutOfMemoryError), \
                self.assertRaises(torch.cuda.OutOfMemoryError):
            moss_input.enable(model, "cuda", None)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class InputFusion(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("SM80+")
        self.ctx = training_math(True)
        self.ctx.__enter__()
        self.addCleanup(self.ctx.__exit__, None, None, None)
        torch.manual_seed(521)
        self.device = torch.device("cuda", 0)
        self.norm = Norm(3072).bfloat16().to(self.device).requires_grad_(False)
        self.norm.weight.normal_()
        self.norm.fused = True
        self.x = torch.randn(2, 137, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        self.mod = torch.randn(2, 6, 3072, dtype=self.x.dtype, device=self.device)
        self.base = FrozenProjection(torch.zeros((16, 3072), dtype=torch.int8, device=self.device),
                                     scale=torch.ones(16, device=self.device), rotation=256)

        def emit(*a, **kw):
            pass

        self.base.kernels = cuda_ops.build_kernels(self.device, True, emit)
        self.stats = int8_kernels.enable(self.base, self.device, emit, experimental=True)
        self.plan = moss_input.Plan(moss_input._compile(self.device))

    def test_disabled_convrot_cannot_be_reintroduced_by_input_fusion(self):
        self.base.kernels = cuda_ops.build_kernels(self.device, True, lambda *a, **kw: None)
        stats = int8_kernels.enable(self.base, self.device, lambda *a, **kw: None,
                                    experimental=True, convrot=False)
        self.assertEqual(stats.status, "disabled")
        self.assertIsNone(self.plan.apply(self.x, self.mod, self.norm, 0, self.base))
        self.assertEqual(self.plan.summary()["fallbacks"], {"rotation": 1})
        self.assertEqual(stats.used, 0)

    def test_probe_does_not_change_rng_or_report_training_hits(self):
        model = SimpleNamespace(layers=[SimpleNamespace(proj=dict(q=self.base, ffn_up_gate=self.base))])
        rng = torch.cuda.get_rng_state(self.device)
        for rotation in (0, 256):
            self.base.rotation = rotation
            plan = moss_input.enable(model, self.device, lambda name, **kw: self.fail(kw))
            self.assertIsNotNone(plan.kernel)
            self.assertEqual(plan.summary()["calls"], 0)
            self.assertEqual(self.stats.used, 0)
            self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state(self.device)))

    def test_modulation_both_slots_and_cached_codes(self):
        x, w = self.x, self.norm.weight
        for r in (0, 256):
            self.base.rotation = r
            for slot in (0, 3):
                with self.subTest(rotation=r, slot=slot):
                    y, seed = self.plan.apply(x, self.mod, self.norm, slot, self.base)
                    a, b = self.mod[:, slot:slot+2].chunk(2, dim=1)
                    ref = torch.addcmul(a, F.rms_norm(x, (3072,), w, 1e-6), 1+b)
                    self.assertLess((y.float()-ref.float()).norm()/ref.float().norm(), .001)
                    dy = torch.randn_like(y)
                    grad = torch.autograd.grad(y, x, dy)[0]
                    expected = torch.autograd.grad(ref, x, dy)[0]
                    self.assertLess((grad.float()-expected.float()).norm()/expected.float().norm(), .001)
                    q, s = cuda_ops._encode(y, self.base.scale, False, self.base.kernels, r)
                    with cuda_ops.share_input(y, seed), patch.object(cuda_ops, "_encode_input") as encode:
                        actual, scales = cuda_ops._activation(y, self.base, self.base.scale)
                        encode.assert_not_called()
                    self.assertTrue(torch.equal(q, actual))
                    self.assertTrue(torch.equal(s, scales))
        self.assertEqual(self.plan.summary()["used"], 4)
        self.assertEqual(self.stats.used, 2)

    def test_rejects_hooks_trainable_modulation_and_incompatible_shapes(self):
        for x, mod in ((self.x[:, ::2], self.mod), (self.x, self.mod.clone().requires_grad_()),
                       (self.x, self.mod[:, :5]), (self.x.float(), self.mod)):
            self.assertIsNone(self.plan.apply(x, mod, self.norm, 0, self.base))
        with self.norm.register_forward_hook(lambda *args: None):
            self.assertIsNone(self.plan.apply(self.x, self.mod, self.norm, 0, self.base))
        self.assertEqual(self.plan.summary()["fallbacks"], {"layout": 5})
