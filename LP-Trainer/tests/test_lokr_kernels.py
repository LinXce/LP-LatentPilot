"""LoKr worker eligibility, memory and CUDA contracts."""
import os
import unittest
from unittest.mock import patch

import torch

from lp_trainer.components.moss_image.memory import MIB, gate_retention, projection_retention, retention
from lp_trainer.kernels import int8_gemm, lokr
from lp_trainer.kernels.registry import describe
from lp_trainer.methods.lokr import LoKrLinear
from lp_trainer.models import cuda_ops
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math


def silent(*args, **kwargs):
    pass


class LoKrPolicy(unittest.TestCase):
    def setUp(self):
        self.opts = dict(factor=0, rank=32, dropout=0., targets="all", blocks=list(range(10, 42)))
        self.rt = dict(compute_mode="fast_int8", activation_offload=False, device="cuda")
        self.cfg = dict(runtime=self.rt, training=dict(gradient_checkpointing=True),
                        components=dict(adapter="lokr", base_model="moss_image_base"), lokr=self.opts)

    def test_only_opted_in_moss_training(self):
        for model in ("moss_image_base", "moss_image_sft"):
            self.cfg["components"]["base_model"] = model
            for key in ("lokr_mix", "lokr_projection", "ffn_gate"):
                self.assertEqual(describe(self.cfg)[key], "candidate")
        for key, value in (("compute_mode", "deterministic"), ("device", "cpu"), ("kernel_mode", "legacy")):
            with patch.dict(self.rt, {key: value}):
                self.assertNotIn("candidate", describe(self.cfg).values())
        for model in ("anima", "krea2"):
            with patch.dict(self.cfg["components"], base_model=model):
                self.assertEqual(describe(self.cfg)["lokr_mix"], "model")
        for key, value in (("factor", 4), ("dropout", .2), ("rank", 7)):
            with patch.dict(self.opts, {key: value}):
                self.assertEqual(describe(self.cfg)["lokr_mix"], key)
        with patch.dict(self.rt, int8_gemm="legacy"):
            self.assertEqual(describe(self.cfg)["lokr_mix"], "candidate")
            self.assertEqual(describe(self.cfg)["lokr_projection"], "disabled")
            self.assertEqual(describe(self.cfg)["ffn_gate"], "forward_disabled")

    def test_attention_reuses_only_lokr_surplus_and_includes_both_sides_of_the_mix(self):
        rows, width, rank = 4300, 3072, 32
        plan = dict(microbatch_token_rows=rows, attention_rows=4352)
        dit = dict(dim=width, ffn_dim=8192, num_heads=24, num_layers=42)
        per_layer = 2 * ((4 * rows + 4352) * width + 4 * (64 + rank * (16 * rows + 768)))
        gates, used = gate_retention(plan, self.cfg, dit, 0, 7000 * MIB)
        self.assertEqual(gates, 32)
        for available, expected in ((0, 0), (per_layer - 1, 0), (per_layer, 1),
                                    (6 * per_layer, 6), (33 * per_layer, 32)):
            budget = used + available
            retain, keep, cost = retention(plan, self.cfg, dit, budget + 256 * MIB, 0, fused=True)
            self.assertTrue(retain)
            self.assertEqual(keep, 0)
            self.assertEqual(cost, used + expected * per_layer)
            self.assertEqual(projection_retention(plan, self.cfg, dit, gates, used, cost), (expected, cost))
            self.assertEqual(gate_retention(plan, self.cfg, dit, 0, cost), (gates, used))
        for fields in (dict(targets="ffn"), dict(factor=4), dict(rank=0), dict(projections=["q"])):
            with patch.dict(self.opts, fields):
                self.assertEqual(projection_retention(plan, self.cfg, dit, gates, used, used + per_layer), (0, used))

    def test_gate_budget_counts_all_eight_rows_and_respects_opt_out(self):
        plan = dict(microbatch_token_rows=4300)
        dit = dict(dim=3072, ffn_dim=8192, num_heads=24, num_layers=42)

        def count(cap=5800):
            self.rt["activation_cache_mib"] = cap
            _, keep, budget = retention(plan, self.cfg, dit, 10000*MIB, 0, fused=True)
            gates, cost = gate_retention(plan, self.cfg, dit, keep, budget)
            self.assertEqual(keep, 0)
            self.assertLessEqual(cost, budget)
            self.assertLessEqual(budget, cap*MIB)
            if gates:
                self.assertEqual(cost, 32*(4300*(6144+96)+64*(16*4300+2432))+gates*2*4300*16384)
            return gates

        self.assertEqual(count(), 32)
        self.assertTrue(0 < count(3300) < 32)
        self.assertEqual(count(0), 0)
        with patch.dict(self.rt, lora_forward="legacy"):
            self.assertEqual(count(), 32)
        for key, value in (("ffn_gate_cache", False), ("low_vram", True), ("int8_gemm", "legacy"),
                           ("activation_offload", True), ("compute_mode", "fast_bf16")):
            with patch.dict(self.rt, {key: value}):
                self.assertEqual(count(), 0)
        for key, value in (("blocks", [10, 30]), ("targets", "attention"), ("factor", 4),
                           ("rank", 0), ("rank", 128), ("dropout", .1)):
            with patch.dict(self.opts, {key: value}):
                self.assertEqual(count(), 0)

    def test_factor16_full_and_decomposed_cache_boundaries(self):
        rows, padded, width, hidden = 4217, 4352, 3072, 8192
        plan = dict(microbatch_token_rows=rows, attention_rows=padded)
        dit = dict(dim=width, ffn_dim=hidden, num_heads=24, num_layers=42)
        self.opts.update(factor=16)
        gate = rows * 16384 * 2
        for rank in (0, 16, 32, 64, 128, 192):
            with self.subTest(rank=rank):
                self.opts["rank"] = rank
                for key in ("lokr_mix", "lokr_projection", "ffn_gate"):
                    self.assertEqual(describe(self.cfg)[key], "candidate")
                adapter = (rank * (32 * rows + 1216) if rank
                           else rows * (3072 + 8192) + 3 * 192 * 512)
                fixed = 32 * (padded * (6144 + 96) + 2 * adapter)
                for n in (1, 12, 32):
                    limit = fixed + n * gate
                    self.assertEqual(gate_retention(plan, self.cfg, dit, 0, limit), (n, limit))
                    self.assertEqual(gate_retention(plan, self.cfg, dit, 0, limit - 1)[0], n - 1)
                q = 256 + (rank * (32 * rows + 384) if rank else 2 * rows * width + 192 ** 2)
                group = 2 * ((4 * rows + padded) * width + 4 * q)
                used = fixed + 32 * gate
                for count in (0, 3, 31):
                    limit = used + count * group
                    self.assertEqual(projection_retention(plan, self.cfg, dit, 32, used, limit + group - 1),
                                     (count, limit))
                    self.assertEqual(retention(plan, self.cfg, dit, limit + 256 * MIB, 0, fused=True),
                                     (True, 0, limit))
        for patch_opts in (dict(factor=4), dict(rank=17), dict(dropout=.1), dict(rank_dropout=.1),
                           dict(module_dropout=.1), dict(blocks=[3, 25])):
            with patch.dict(self.opts, patch_opts):
                self.assertEqual(gate_retention(plan, self.cfg, dit, 0, 20000 * MIB)[0], 0)
        with patch.dict(self.cfg["training"], adapter_precision="fp32"):
            self.assertEqual(describe(self.cfg)["lokr_mix"], "adapter_precision")
            self.assertEqual(gate_retention(plan, self.cfg, dit, 0, 20000 * MIB)[0], 0)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class LoKrCUDA(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("SM80+")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.enterContext(torch.random.fork_rng(devices=[self.device.index]))
        self.enterContext(training_math(True))
        torch.manual_seed(113)
        w = torch.randint(-120, 120, (3072, 3072), device=self.device, dtype=torch.int8)
        self.base = FrozenProjection(w, scale=torch.rand(3072, 1, device=self.device)*.0002)
        self.base.kernels = cuda_ops.build_kernels(self.device, True, silent)
        self.base.gemm_plan = int8_gemm.Plan(self.device, silent, False)

    def layer(self, rank, factor=8):
        opts = dict(rank=rank, alpha=0 if not rank else 1.25*rank, factor=factor, dropout=0.)
        layer = LoKrLinear(self.base, opts, self.device)
        with torch.no_grad():
            (layer.lokr_w2_a if rank else layer.lokr_w2).normal_(std=.015)
        return layer

    def test_fused_factor_gradients_without_global_transposes(self):
        for factor, rank in ((8, 32), (8, 0), (16, 32), (16, 0)):
            plan = lokr.enable([self.layer(rank, factor)], self.device, silent, backward=True)
            for required in (True, False):
                with self.subTest(factor=factor, rank=rank, dx=required):
                    x = torch.randn(1, 1051, factor, rank or 3072 // factor, device=self.device,
                                    dtype=torch.bfloat16, requires_grad=required)
                    w = torch.randn(factor, factor, device=self.device, dtype=x.dtype, requires_grad=True)
                    dy = torch.randn_like(x)
                    inputs = (x, w) if required else (w,)
                    ref = torch.autograd.grad((x.mT @ w.T).mT, inputs, dy)
                    actual = torch.autograd.grad(plan.mix(x, w), inputs, dy)
                    if required:
                        torch.testing.assert_close(actual[0], ref[0], rtol=0, atol=0)
                    dw = dy.mT.reshape(-1, factor).float().T @ x.detach().mT.reshape(-1, factor).float()
                    self.assertLess(float((actual[-1].float() - dw).norm() / dw.norm()), .003)
            self.assertEqual(plan.backward.summary()["used"], 2, plan.backward.summary())

    def test_full_and_low_rank_tails_on_current_stream(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for factor, rank in ((8, 0), (8, 16), (8, 32), (8, 64),
                                 (16, 0), (16, 16), (16, 32), (16, 64), (16, 128), (16, 192)):
                with self.subTest(factor=factor, rank=rank):
                    layer = self.layer(rank, factor)
                    x = torch.randn(1, 131, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
                    dy = torch.randn_like(x)
                    params = (x, *(p for p in layer.parameters() if p.requires_grad))
                    ref = layer(x)
                    gradients = torch.autograd.grad(ref, params, dy)
                    state = torch.cuda.get_rng_state()
                    plan = lokr.enable([layer], self.device, silent)
                    actual = layer(x)
                    self.assertTrue(torch.equal(torch.cuda.get_rng_state(), state))
                    self.assertTrue(torch.equal(actual, ref))
                    for a, b in zip(torch.autograd.grad(actual, params, dy), gradients, strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                    self.assertEqual(plan.summary()["used"], 1)
                    self.assertEqual(plan.summary()["factor16_used"], int(factor == 16))
                    self.assertEqual(plan.summary()["fused_projections"], 1)
        stream.synchronize()

    def test_independent_mixing_and_projection_match_native_output_and_gradients(self):
        for mix, project in ((False, True), (True, False), (True, True), (False, False)):
            for factor, rank in ((8, 32), (16, 0), (16, 32)):
                with self.subTest(mix=mix, project=project, factor=factor, rank=rank):
                    layer = self.layer(rank, factor)
                    x = torch.randn(1, 129, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
                    dy = torch.randn_like(x)
                    params = (x, *(p for p in layer.parameters() if p.requires_grad))
                    ref = layer(x)
                    expected = torch.autograd.grad(ref, params, dy)
                    with patch.object(lokr, "_compile", wraps=lokr._compile) as compile_kernel:
                        plan = lokr.enable([layer], self.device, silent, mix=mix, projection=project)
                        self.assertEqual(compile_kernel.called, mix)
                    actual = layer(x)
                    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                    for grad, want in zip(torch.autograd.grad(actual, params, dy), expected, strict=True):
                        torch.testing.assert_close(grad, want, rtol=0, atol=0)
                    if not (mix or project):
                        self.assertIsNone(plan)
                        continue
                    self.assertEqual(plan.summary()["used"], int(mix))
                    self.assertEqual(plan.fused_calls, int(project))
                    if project:
                        self.assertEqual(plan.projection.summary()["used"], 1)
                        self.assertEqual(plan.projection.summary()["calls"], 1)
                    else:
                        self.assertIsNone(plan.projection)

    def test_factor_probe_is_independent_and_dropout_or_precision_can_opt_out(self):
        a, b, c, d = (self.layer(32, factor) for factor in (8, 16, 16, 16))
        c.module_dropout = .1
        d.compute_dtype = torch.float32
        plan = lokr.enable([a, b, c, d], self.device, silent)
        self.assertIsNone(c.mix_plan)
        self.assertIsNone(d.mix_plan)
        x = torch.randn(1, 67, 3072, device=self.device, dtype=torch.bfloat16)
        with patch.object(lokr, "_matches", side_effect=[False, True]) as probe:
            for _ in range(2):
                a(x)
                b(x)
            self.assertEqual(probe.call_count, 2)
        self.assertEqual(plan.summary()["signatures"], 2)
        self.assertEqual(plan.summary()["fallbacks"], {"mismatch": 2})
        self.assertEqual(plan.summary()["factor16_used"], 2)
        self.assertEqual(plan.summary()["fused_projections"], 2)

    def test_wide_full_matrix_delays_dx_and_handles_frozen_inputs(self):
        plan = lokr.enable([self.layer(0, 16)], self.device, silent)
        for require_dx in (False, True):
            x = torch.randn(1, 131, 16, 512, device=self.device, dtype=torch.bfloat16, requires_grad=require_dx)
            w = torch.randn(16, 16, device=self.device, dtype=x.dtype, requires_grad=True)
            params = (x, w) if require_dx else (w,)
            dy = torch.randn_like(x)
            ref = torch.nn.functional.linear(x.mT, w).mT
            actual = plan.mix(x, w)
            self.assertTrue(torch.equal(actual, ref))
            torch.testing.assert_close(torch.autograd.grad(actual, params, dy), torch.autograd.grad(ref, params, dy),
                                       rtol=0, atol=0)

    def test_rejection_keeps_native_gradients_and_no_sampling_dispatch(self):
        for factor, rank in ((8, 16), (16, 0), (16, 32)):
            with self.subTest(factor=factor, rank=rank):
                self.check_rejection(factor, rank)

    def check_rejection(self, factor, rank):
        layer = self.layer(rank, factor)
        x = torch.randn(1, 129, 3072, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        params = (x, *[p for p in layer.parameters() if p.requires_grad])
        ref = layer(x)
        dy = torch.randn_like(ref)
        grads = torch.autograd.grad(ref, params, dy)
        plan = lokr.enable([layer], self.device, silent)
        with patch.object(lokr, "_matches", return_value=False) as probe:
            for _ in range(2):
                y = layer(x)
                self.assertTrue(torch.equal(y, ref))
                for a, b in zip(torch.autograd.grad(y, params, dy), grads, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(probe.call_count, 1)
        self.assertEqual(plan.summary()["fallbacks"], {"mismatch": 2})
        self.assertEqual(plan.fused_calls, 0)
        with torch.no_grad():
            layer.eval()(x)
        self.assertEqual(plan.summary()["calls"], 2)
        with patch.object(lokr, "_compile", side_effect=OSError("no compiler")):
            self.assertIsNone(lokr.enable([self.layer(rank, factor)], self.device, silent))
        with patch.object(lokr, "_compile", side_effect=torch.cuda.OutOfMemoryError()):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                lokr.enable([self.layer(rank, factor)], self.device, silent)
