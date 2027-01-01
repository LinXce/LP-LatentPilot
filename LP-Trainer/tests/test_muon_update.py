"""CUDA pointwise fusion is optional and must preserve the MatrixMuon state format."""

import copy
import os
import unittest
from unittest.mock import Mock, patch

import torch

from lp_trainer.kernels import muon_update as mu
from lp_trainer.muon import MatrixMuon
from lp_trainer.runtime import training_math


class MuonPolicyTests(unittest.TestCase):
    @patch("torch.cuda.get_device_capability", return_value=(8, 0))
    def test_cpu_compile_failure_and_allocation_failure(self, cap):
        emit = Mock()
        self.assertIsNone(mu.build(torch.device("cpu"), emit))
        cap.assert_not_called()
        device = torch.device("cuda:0")
        with patch.object(mu, "_compile", side_effect=RuntimeError("unavailable")):
            self.assertIsNone(mu.build(device, emit))
        self.assertEqual(emit.call_args.args, ("warning",))
        with patch.object(mu, "_compile", side_effect=torch.cuda.OutOfMemoryError("oom")):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                mu.build(device, emit)

    def test_auto_layout_and_rejected_probe_do_not_modify_optimizer(self):
        plan = mu.Plan(torch.device("cpu"), None, auto=True)
        a, b = torch.randn(3, 11), torch.randn(11, 3)
        a.grad = torch.ones_like(a)
        b.grad = a.grad.mT
        optimizer = MatrixMuon([a, b])
        optimizer.kernel_plan = plan
        optimizer.step()
        self.assertEqual(plan.summary()["fallbacks"], {"shape_policy": 1, "layout": 1})
        b.grad = torch.randn_like(b)
        before = b.clone()
        velocity = optimizer.state[b]["momentum_buffer"]
        old = velocity.clone()
        with patch.object(mu, "_probe", return_value=False) as probe:
            for _ in range(2):
                self.assertFalse(plan.eligible([b], [velocity], optimizer.param_groups[0]))
        self.assertEqual(probe.call_count, 1)
        self.assertTrue(torch.equal(b, before) and torch.equal(velocity, old))
        self.assertEqual(plan.summary()["fallbacks"]["mismatch"], 2)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and not torch.version.hip and torch.cuda.get_device_capability()[0] >= 8, "CUDA SM80+ opt-in")
class MuonCUDATests(unittest.TestCase):
    def test_fused_groups_odd_tails_transpose_nesterov_and_state_restore(self):
        device = torch.device("cuda", torch.cuda.current_device())
        rng = torch.Generator(device=device).manual_seed(108)
        for auto in (False, True):
            with self.subTest(auto=auto), training_math(True):
                plan = mu.build(device, self.fail_compile, auto=auto)
                self.assertIsNotNone(plan)
                state = torch.cuda.get_rng_state(device)
                for m in (0., .2, .5, .8, .95, .99):
                    for nesterov in (True, False):
                        self.assertTrue(mu._probe(plan.kernels, device, m, nesterov))
                self.assertTrue(torch.equal(state, torch.cuda.get_rng_state(device)))
                source = [torch.randn(shape, generator=rng, device=device)
                          for shape in [(81, 17)] * 35 + [(9, 123)] * 3 + [(257, 8)]]
                copies = [p.clone() for p in source]

                def make(params):
                    return MatrixMuon([dict(params=params[:35], momentum=.95),
                                       dict(params=params[35:], nesterov=False, momentum=.5,
                                            adjust_lr_fn="match_rms_adamw", lr=.00005)],
                                      weight_decay=.11, lr=.001)

                orig, opt = make(source), make(copies)
                opt.kernel_plan = plan
                for i in range(4):
                    for j, (a, b) in enumerate(zip(source, copies, strict=True)):
                        a.grad = b.grad = (None if j == i else torch.randn(
                            a.shape, generator=rng, device=device))
                    prev = copies[-1]._version
                    orig.step()
                    opt.step()
                    self.assertGreater(copies[-1]._version, prev)
                    for a, b in zip(source, copies, strict=True):
                        self.assertTrue(torch.equal(a, b))
                        if a.grad is not None:
                            self.assertTrue(torch.equal(orig.state[a]["momentum_buffer"],
                                                       opt.state[b]["momentum_buffer"]))
                    if i == 2:
                        saved = copy.deepcopy(opt.state_dict())
                        self.assertEqual(set(saved), {"state", "param_groups"})
                        opt = make(copies)
                        opt.load_state_dict(saved)
                        self.assertIsNone(opt.kernel_plan)
                report = plan.summary()
                self.assertEqual(report["used"], 6 if auto else 9)
                self.assertEqual(report["fallbacks"], {"shape_policy": 3} if auto else {})

    def test_specialized_widths_are_bitwise_equal_including_short_final_group(self):
        device = torch.device("cuda:0")
        rng = torch.Generator(device=device).manual_seed(91)
        plan = mu.build(device, self.fail_compile, auto=False)
        for count, expected in ((1, 4), (4, 4), (5, 8), (8, 8), (10, 16), (16, 16), (17, 32), (35, 32)):
            with self.subTest(count=count), training_math(True):
                params = [torch.randn(257, 32, device=device, generator=rng) for _ in range(count)]
                copies = [p.clone() for p in params]
                ref, opt = MatrixMuon(params), MatrixMuon(copies)
                opt.kernel_plan = plan
                self.assertEqual(plan._width(count), expected)
                for _ in range(3):
                    for p, q in zip(params, copies, strict=True):
                        p.grad = q.grad = torch.randn(p.shape, device=device, generator=rng)
                    ref.step()
                    opt.step()
                    for p, q in zip(params, copies, strict=True):
                        self.assertTrue(torch.equal(p, q))
                        self.assertTrue(torch.equal(ref.state[p]["momentum_buffer"], opt.state[q]["momentum_buffer"]))
        self.assertEqual(plan.summary()["compact_calls"], 18)
        self.assertEqual(plan.summary()["used"], 24)
        self.assertEqual(plan.summary()["fallbacks"], {})

    def fail_compile(self, event, **kw):
        self.fail(str((event, kw)))
