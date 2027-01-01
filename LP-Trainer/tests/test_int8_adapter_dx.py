"""The direct INT8 path owns precisely one LoRA input gradient, even on rejection."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from lp_trainer.kernels import int8_adapter_dx as edge, int8_gemm, lora_grad
from lp_trainer.models import cuda_ops


class AdapterInputs(TestCase):
    def test_shape_gate_omits_short_sequences_large_ranks_and_slow_butterflies(self):
        for shape in ((517, 3072, 3072, 16, False, "mma"), (4217, 3072, 8192, 64, False, None),
                      (4217, 16384, 3072, 32, False, None), (4217, 3072, 3072, 32, False, "butterfly"),
                      (2048, 3072, 8192, 32, True, None), (4217, 3072, 8192, 64, False, "other")):
            self.assertFalse(edge.worthwhile(*shape), shape)
        for shape in ((4217, 3072, 8192, 32, True, None), (4217, 16384, 3072, 64, False, "mma"),
                      (4217, 3072, 8192, 64, False, "butterfly"), (8434, 3072, 3072, 16, True, None)):
            self.assertTrue(edge.worthwhile(*shape), shape)

    def test_rejects_before_compilation_when_standalone_or_contiguity_checks_fail(self):
        planner = edge.Plan()
        with patch.object(edge, "_compile", side_effect=AssertionError):
            self.assertFalse(planner.apply(None, None, None, (None, None, None), None, None, None))
            adapter = lora_grad.Plan({})
            out = torch.empty(2049, 3072, dtype=torch.bfloat16)
            low = torch.empty(2049, 32, dtype=torch.bfloat16)[:, ::2]
            down = torch.empty(16, 3072)
            parts = torch.empty(2049, 3072, dtype=torch.int8), None, None, None
            self.assertFalse(planner.apply(parts, out, adapter, (low, down, object()), None, None, None))
        self.assertEqual(planner.summary()["fallbacks"], {"gradient_unavailable": 1, "layout": 1})

    def test_narrow_variant_requires_its_own_probe_and_keeps_original_blas_fallback(self):
        main, small = object(), object()
        adapter = lora_grad.Plan({16: main})
        weight = SimpleNamespace(is_cuda=True, device="cuda:0")
        for accept in (True, False):
            key = (4217 if accept else 8434, 6144, 16)
            with patch.object(lora_grad, "_compile", return_value=small), \
                    patch.object(lora_grad, "_matches", side_effect=[False, accept]) as probe:
                self.assertEqual(adapter._select(key, main, weight), accept)
                self.assertIs(probe.call_args.args[0], small)
                self.assertEqual(key in adapter.narrow_shapes, accept)

    def test_rotated_rejection_reuses_first_gemm_and_falls_back_once(self):
        kernels = edge.Plan()
        inverse, add = Mock(), Mock()
        rot = Mock()
        rot.apply.return_value = False
        kernels.inverses["mma"] = rot
        adapter = SimpleNamespace(alternate={}, add_input=add)
        parts = (torch.empty(2049, 3072, dtype=torch.int8), None, 1, 2)
        out = torch.empty(2049, 3072, dtype=torch.bfloat16)
        prepared = (torch.empty(2049, 16, dtype=torch.bfloat16), torch.empty(16, 3072), object())
        with patch.object(edge.byte_gemm, "launch") as gemm:
            self.assertTrue(kernels.apply(parts, out, adapter, prepared, object(), "mma", inverse))
            gemm.assert_called_once()
        inverse.assert_called_once_with(out, 1, out)
        add.assert_called_once_with(out, prepared)

    def test_direct_and_transpose_fallback_each_restore_the_edge_once(self):
        dy = torch.ones(1, 16, 128, dtype=torch.bfloat16)
        parts = torch.ones(16, 128, dtype=torch.int8), torch.ones(128, 128, dtype=torch.int8), None, None
        prepared = object()
        for direct_ok, fused in ((False, False), (True, False), (True, True)):
            with self.subTest(direct_ok=direct_ok, fused=fused):
                def separate(out, tag):
                    self.assertIs(tag, prepared)
                    out.add_(3)

                def merged(operands, out, *args):
                    if fused:
                        out.fill_(4)
                    return fused

                plan = int8_gemm.Plan(torch.device("cpu"), Mock(), False)
                plan.adapter_dx = SimpleNamespace(apply=merged)
                grad = SimpleNamespace(add_input=Mock(side_effect=separate))
                base = SimpleNamespace(gemm_plan=plan, rotation=0, training=True, kernels={}, lora_grad=grad)
                with (patch.object(cuda_ops, "int8_operands", return_value=parts),
                      patch.object(cuda_ops, "_backward_weight", return_value=parts[1]) as transpose,
                      patch.object(plan, "project", return_value=dy.clone()),
                      patch.object(plan, "_get", return_value=object()),
                      patch.object(int8_gemm, "_valid", return_value=True),
                      patch.object(int8_gemm, "_probe", return_value=direct_ok),
                      patch.object(int8_gemm, "_launch", side_effect=lambda *a, **kw: a[5].fill_(1)) as gemm):
                    actual = cuda_ops.int8_product(dy, base, True, lora=prepared)
                self.assertTrue(torch.equal(actual, dy * 4))
                self.assertEqual(grad.add_input.call_count, int(not fused))
                self.assertEqual(transpose.call_count, int(not direct_ok))
                self.assertEqual(gemm.call_count, int(direct_ok and not fused))
