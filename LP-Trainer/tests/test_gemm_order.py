"""The INT8 CTA order can change reuse, never tensor layout or reduction order."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from lp_trainer.kernels import gemm_order
from lp_trainer.kernels import int8_gemm as gemm
from lp_trainer.models.moss import MossDiT
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import training_math

DEVICE = torch.device("cuda", 0)
PROPS = SimpleNamespace(multi_processor_count=84, L2_cache_size=64 << 20,
                        shared_memory_per_multiprocessor=100 << 10)
GPU = gemm_order.Hardware(84, 64 << 20, 168)


class OrderTests(unittest.TestCase):
    def test_moss_tiles_and_memory_limits(self):
        choose = gemm_order.group_size
        for width in (8192, 16384):
            self.assertEqual(choose(GPU, 67, 3072, width), 0)
        for inner, tiles, expected in ((3072, 33, 0), (3072, 67, 8), (8192, 64, 0),
                                       (8192, 65, 8), (16384, 32, 0), (16384, 33, 8),
                                       (16384, 17, 0), (1536, 67, 0)):
            self.assertEqual(choose(GPU, tiles, inner, 3072), expected)
        self.assertEqual(choose(GPU._replace(l2=32 << 20), 67, 16384, 3072), 0)
        self.assertEqual(choose(GPU._replace(l2=128 << 20), 67, 8192, 3072), 0)
        self.assertEqual(choose(gemm_order.Hardware(42, 32 << 20, 84), 67, 8192, 3072), 4)

    def test_token_groups_and_actual_uses(self):
        choose = gemm_order.token_group
        self.assertEqual(choose(GPU, 7, 3072, 16384), 0)
        self.assertEqual(choose(GPU, 65, 3072, 16384), 14)
        self.assertNotEqual(choose(GPU, 33, 3072, 16384), choose(GPU, 65, 3072, 16384))
        self.assertEqual(choose(GPU._replace(l2=8 << 20), 65, 8192, 3072), 0)
        order = gemm_order.TokenOrder(GPU)
        order.record(4219, 3072, 3072, 0)
        order.record(8533, 3072, 3072, 8)
        self.assertEqual(order.summary()["used"], 1)
        self.assertEqual(order.summary()["calls"], 2)

    def test_missing_properties_and_oom(self):
        for props in (None, SimpleNamespace(), SimpleNamespace(**{**vars(PROPS), "L2_cache_size": 0})):
            with patch.object(torch.cuda, "get_device_properties", return_value=props):
                self.assertIsNone(gemm_order.hardware(DEVICE))
        with patch.object(torch.cuda, "get_device_properties", side_effect=RuntimeError("missing")):
            self.assertIsNone(gemm_order.hardware(DEVICE))
        with patch.object(torch.cuda, "get_device_properties", side_effect=torch.cuda.OutOfMemoryError()):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                gemm_order.hardware(DEVICE)

    def test_experimental_moss_sm120_only(self):
        projection = FrozenProjection(torch.zeros(1, 1, dtype=torch.int8))
        projection.kernels = {"int8": True}
        for spec, cap, policy, expected in ((MossDiT, (12, 0), "experimental", GPU),
                                            (MossDiT, (12, 0), "auto", None),
                                            (MossDiT, (8, 9), "experimental", None),
                                            (torch.nn.Module, (12, 0), "experimental", None)):
            model = Mock(spec=spec)
            model.modules.return_value = [projection]
            runtime = dict(int8_gemm="fused", kernel_mode=policy)
            with patch.object(torch.cuda, "get_device_capability", return_value=cap), \
                    patch.object(torch.cuda, "get_device_properties", return_value=PROPS) as inspect:
                plan = gemm.enable(model, DEVICE, runtime, Mock())
                self.assertEqual(plan.hardware, expected)
                self.assertEqual(inspect.call_count, int(cap == (12, 0)))  # Also sizes dY streaming on SM120.
                self.assertEqual(plan.gradient_rows, 1792 if cap == (12, 0) else 0)
                self.assertIsNone(gemm.enable(model, DEVICE, dict(runtime, int8_gemm="legacy"), Mock()))

    def test_low_vram_keeps_auto_policy_and_falls_back_to_original_order(self):
        def parts(inner):
            return tuple(torch.empty(shape, device="meta") for shape in
                         ((8508, inner), (inner, 3072), (8508, 1), (3072, 1)))
        base = SimpleNamespace(kernels={}, low_vram=True)
        for cause in ("compiler", "mismatch", None):
            plan = gemm.Plan(DEVICE, Mock(), True)
            plan.hardware = GPU
            original, grouped = Mock(), Mock()
            with patch.object(gemm, "_valid", return_value=True), \
                    patch.object(gemm, "_compile", side_effect=[original, OSError() if cause == "compiler" else grouped]), \
                    patch.object(gemm, "_probe", side_effect=[True, cause != "mismatch"]):
                self.assertIsNone(plan.project(parts(16384), base, False))
                for _ in range(2):
                    self.assertEqual(plan.project(parts(8192), base, False).shape, (8508, 3072))
            self.assertEqual((original.call_count, grouped.call_count), (2, 0) if cause else (0, 2))
            stats = plan.summary()
            self.assertEqual(stats["used"], 2)
            self.assertEqual(stats["grouped_calls"], 0 if cause else 2)
            self.assertEqual(stats["grouped"]["fallbacks"], {cause: 2} if cause else {})
            self.assertEqual(stats["grouped"]["shapes"], {} if cause else {"8192x3072": 2})
            self.assertEqual(stats["fallbacks"], {"shape_policy": 1})

    def test_grid_covers_each_output_tile_once_even_with_padding(self):
        for rows, cols in ((1, 128), (129, 384), (4217, 3072), (8508, 16384), (65535, 3072)):
            codes = torch.empty((rows, 128), device="meta", dtype=torch.int8)
            out = torch.empty((rows, cols), device="meta", dtype=torch.bfloat16)
            tiles = (rows + 127) // 128
            expected = {(i, j) for i in range(tiles) for j in range(cols // 128)}
            for group in (0, 1, 8, 12, 16, tiles):
                kernel = Mock()
                gemm._launch(kernel, codes, None, None, None, out, True, group=group)
                x, y, z = kernel.call_args.kwargs["grid"]
                if not group:
                    self.assertEqual((x, y, z), (cols // 128, tiles, 1))
                    continue
                actual = [(k*x+i, j) for k in range(z) for j in range(y) for i in range(x)
                          if (k*x+i)*128 < rows]
                self.assertEqual(len(actual), len(expected))
                self.assertEqual(set(actual), expected)


@unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
class OrderCudaTests(unittest.TestCase):
    def setUp(self):
        if torch.version.hip or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("SM120")
        self.enterContext(training_math(True))

    def test_real_dispatch_on_moss_forward_and_backward(self):
        if torch.cuda.mem_get_info()[0] < 2 << 30:
            self.skipTest("needs 2 GiB free")
        device = torch.device("cuda", torch.cuda.current_device())
        rng = torch.Generator(device=device).manual_seed(711)
        base = SimpleNamespace(kernels={}, rotation=0)
        regular = gemm.Plan(device, Mock(), False)
        grouped = gemm.Plan(device, Mock(), False)
        grouped.hardware = GPU  # Exercise the exact same dispatch region on any SM120.
        for rows, k, backward in ((4217, 16384, True), (8508, 8192, False), (8508, 3072, False)):
            parts = (torch.randint(-127, 128, (rows, k), device=device, dtype=torch.int8, generator=rng),
                     torch.randint(-127, 128, (3072, k), device=device, dtype=torch.int8, generator=rng).T,
                     torch.rand(rows, 1, device=device, generator=rng) * .008,
                     torch.rand(3072, 1, device=device, generator=rng) * .0002)
            ref = regular.project(parts, base, backward)
            actual = grouped.project(parts, base, backward)
            self.assertTrue(torch.equal(ref, actual))
        self.assertEqual(grouped.summary()["grouped_calls"], 3)
        self.assertEqual(grouped.summary()["grouped"]["shapes"], {"16384x3072": 1, "8192x3072": 1,
                                                                  "3072x3072": 1})
        self.assertEqual(regular.summary()["grouped_calls"], 0)

    def test_every_epilogue_matches_original_with_ragged_last_slab(self):
        device = torch.device("cuda", torch.cuda.current_device())
        rng = torch.Generator(device=device).manual_seed(301)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            rows, inner, cols = 2077, 192, 384

            def bf(*shape):
                return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=rng)

            def i8(count):
                return torch.randint(-128, 128, (count, inner), device=device, dtype=torch.int8, generator=rng)

            args = (i8(rows), i8(cols).T, torch.rand(rows, 1, device=device, generator=rng),
                    torch.rand(cols, 1, device=device, generator=rng))
            for kind in (0, 32, (32, 8), "lokr"):
                residual = bf(rows, cols)
                low, up = (bf(rows, 32), bf(cols, 32)) if kind in (32, (32, 8)) else (None, None)
                reference = None
                for group in (0, 1, 8, 12, 16, 17):
                    out = residual.clone()
                    kernel = gemm._compile(device, kind, bool(group))
                    gemm._launch(kernel, *args, out, kind == 0, low, up, 4., lokr=kind == "lokr", group=group)
                    if reference is not None:
                        self.assertTrue(torch.equal(reference, out), (kind, group))
                    else:
                        reference = out
        stream.synchronize()
