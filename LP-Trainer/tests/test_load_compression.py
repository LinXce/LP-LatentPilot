"""The loading fast path must be invisible to frozen projection math and training RNG."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lp_trainer.components.flow import FlowSession
from lp_trainer.models import load_compression as lc
from lp_trainer.models.quant import compress


class LoadPolicy(unittest.TestCase):
    def test_four_bit_memory_fallback_uses_file_rounding_without_retrying(self):
        from lp_trainer.models.nvfp4_load import load_projection

        encoder = lc.LoadEncoder("cuda:0", "nvfp4")
        weight = torch.randn(128, 256).half()
        expected = load_projection("x", weight, "cpu", torch.float32)
        with patch.object(encoder, "try_encode", side_effect=torch.cuda.OutOfMemoryError) as call:
            for _ in range(2):
                layer = load_projection("x", weight, "cpu", torch.float32, encoder=encoder)
                for name in ("weight", "block", "factor"):
                    self.assertTrue(torch.equal(getattr(layer, name), getattr(expected, name)))
            self.assertEqual(call.call_count, 1)
        self.assertEqual(encoder.misses, {"memory": 2})

    def test_failed_pin_does_not_retry_or_hide_a_failed_encoding(self):
        encoder = lc.LoadEncoder("cuda:0", "int8")
        source = torch.zeros((8, 1024), dtype=torch.float16)
        with patch("lp_trainer.models.paging.available_host_bytes", return_value=3 * 2**30), \
                patch("lp_trainer.models.paging._TransferBuffers", side_effect=MemoryError) as pin, \
                patch.object(torch.Tensor, "is_pinned", return_value=False):
            self.assertIsNone(encoder._buffers(source))
            self.assertIsNone(encoder._buffers(source))
            pin.assert_called_once()
        with patch.object(encoder, "try_encode", side_effect=RuntimeError("device error")):
            with self.assertRaisesRegex(RuntimeError, "device error"):
                encoder.convert(source, "cpu", paged=True)

    def test_only_explicit_fast_modes_and_float_projection_loading(self):
        session = FlowSession()
        seen = []
        def load(part, device, dtype, blocks, storage, **kwargs):
            seen.append((storage, kwargs["accelerate_compression"], kwargs["encoder"] is not None))
            return part
        runtime = dict(base_storage="int8", compute_mode="deterministic")
        session.run = SimpleNamespace(cfg={"runtime": runtime}, parts={"transformer": {}}, emit=None)
        session.device = torch.device("cuda", 0)
        for mode, kernel, storage in (("deterministic", "auto", "int8"),
                                      ("fast_bf16", "legacy", "fp8"),
                                      ("fast_bf16", "auto", "fp8"),
                                      ("fast_int8", "experimental", "int8"),
                                      ("fast_bf16", "auto", "native")):
            runtime.update(compute_mode=mode, kernel_mode=kernel, base_storage=storage)
            session.load_transformer(load, torch.bfloat16, 4)
        session.device = torch.device("cpu")
        runtime.update(base_storage="int8")
        session.load_transformer(load, torch.bfloat16, 0)
        self.assertEqual(seen, [
            ("int8", False, False), ("fp8", True, False), ("fp8", True, True),
            ("int8", True, True), ("native", True, False), ("int8", True, False)])

    def test_incompatible_or_no_compiler_never_attempts_gpu_work(self):
        encoder = lc.LoadEncoder("cuda:0", "int8")
        x = torch.randn(5, 2048, dtype=torch.bfloat16)
        unsupported = (x.float(), x[:, ::2], x[:, :8], x.T, x[:0], x.clone().requires_grad_())
        with patch.object(lc, "_program", side_effect=AssertionError):
            for source in unsupported:
                self.assertIsNone(encoder.try_encode(source, host=False))
        with patch.object(lc, "_program", return_value=(None, "compiler")):
            self.assertIsNone(encoder.try_encode(x, host=False))
        self.assertEqual(encoder.misses, {"layout": len(unsupported), "compiler": 1})
        self.assertIsNone(encoder.uploads)

    def test_page_oom_falls_back_once_and_does_not_modify_input(self):
        x = torch.randn(9, 1024).bfloat16()
        original = x.clone()
        for fused in (False, True):
            encoder = lc.LoadEncoder("cuda:0", "int8", fused=fused)
            results = []
            def fake_compress(weight, precision, *, scratch_device=None):
                if scratch_device is not None:
                    raise torch.cuda.OutOfMemoryError
                return compress(weight, precision)
            with patch.object(encoder, "try_encode", side_effect=torch.cuda.OutOfMemoryError) as kernel, \
                    patch("lp_trainer.models.quant.compress", side_effect=fake_compress) as fallback:
                for _ in range(3):
                    a, s = encoder.convert(x, "cpu", paged=True)
                    b, t = compress(x, "int8")
                    self.assertTrue(torch.equal(a, b) and torch.equal(s, t))
                self.assertEqual(kernel.call_count, int(fused))
                self.assertEqual(fallback.call_count, 3 + int(not fused))
                self.assertFalse(encoder.page_scratch)
                if fused:
                    with self.assertRaises(torch.cuda.OutOfMemoryError):
                        encoder.convert(x, "cuda:0", paged=False)
            encoder.report(lambda name, **info: results.append((name, info)))
            if fused:
                self.assertEqual(results[0][1]["projections"], 3)
                self.assertEqual(results[0][1]["fallback"], {"memory": 3})
            else:
                self.assertFalse(results)
            self.assertTrue(torch.equal(x, original))


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available()
                     and torch.cuda.is_bf16_supported(), "requires an explicitly selected CUDA device")
class FusedLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda", torch.cuda.current_device())
        cls.modes = ("int8", "fp8") if torch.cuda.get_device_capability() >= (8, 9) else ("int8",)

    def check_exact(self, encoder, x, host):
        frozen = x.clone()
        expected = compress(x.to(self.device), encoder.mode)
        cpu_seed = torch.random.get_rng_state()
        cuda_seed = torch.cuda.get_rng_state(self.device)
        result = encoder.try_encode(x, host=host)
        self.assertIsNotNone(result, encoder.misses)
        self.assertTrue(torch.equal(cpu_seed, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(cuda_seed, torch.cuda.get_rng_state(self.device)))
        codes, steps = result
        self.assertEqual(codes.device.type, "cpu" if host else "cuda")
        self.assertTrue(torch.equal(codes.to(self.device).view(torch.uint8), expected[0].view(torch.uint8)))
        self.assertTrue(torch.equal(steps.to(self.device), expected[1]))
        self.assertTrue(torch.equal(x, frozen))

    def test_packing_all_widths_types_and_tie_rounding(self):
        for mode in self.modes:
            encoder = lc.LoadEncoder(self.device, mode)
            for dtype in (torch.bfloat16, torch.float16):
                for width in lc.ROW_WIDTHS:
                    x = torch.randn((13, width)).to(dtype)
                    x[0].zero_()
                    x[1].fill_(1e-15)
                    x[2].zero_()
                    x[2, :9] = torch.tensor([.5, -1.5, 2.5, -3.5, 4.5, 0., -0., 112., 127.])
                    self.check_exact(encoder, x, False)
                    self.check_exact(encoder, x.to(self.device), True)
                x = torch.ones(2049, dtype=dtype, device=self.device)[1:].reshape(2, 1024)
                self.assertIsNone(encoder.try_encode(x, host=False))

    def test_pinned_ring_on_nondefault_stream_tail_and_host_fallback(self):
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream), patch.object(lc, "_CHUNK", 8192):
            for mode in self.modes:
                for available in (0, 3*2**30):
                    encoder = lc.LoadEncoder(self.device, mode)
                    with patch("lp_trainer.models.paging.available_host_bytes", return_value=available):
                        self.check_exact(encoder, torch.randn(107, 3072).bfloat16(), False)
                        self.check_exact(encoder, torch.randn(27, 3072).half(), True)
                    self.assertEqual(encoder.uploads is not None, bool(available))
                    self.assertEqual((encoder.used, encoder.paged), (2, 1))
        stream.synchronize()

    def test_nvfp4_matches_file_encoder_across_chunk_boundaries(self):
        from lp_trainer.models.nvfp4_load import load_projection

        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("E4M3 conversion requires SM89")
        stream = torch.cuda.Stream(device=self.device)
        with torch.cuda.stream(stream), patch.object(lc, "_CHUNK", 2048):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                data = torch.randn(128, 192, dtype=dtype)
                data[1].zero_()
                data[2, :16] = -0.
                data[0, 0] = -128.
                data[3].mul_(1.e-5)
                data[5, :8] = torch.tensor([.5, .75, -1.25, 3., -3.5, 5., 4., 2.5])
                original = data.clone()
                for available in (0, 3 * 2**30):
                    encoder = lc.LoadEncoder(self.device, "nvfp4")
                    cpu_seed = torch.random.get_rng_state()
                    cuda_seed = torch.cuda.get_rng_state(self.device)
                    with patch("lp_trainer.models.paging.available_host_bytes", return_value=available):
                        for home in (self.device, "cpu"):
                            for source in (data, torch.zeros_like(data)):
                                layer = load_projection("x", source, home, torch.bfloat16, encoder=encoder)
                                ref = load_projection("x", source, "cpu", torch.bfloat16)
                                for attr in ("weight", "block", "factor"):
                                    tensor = getattr(layer, attr)
                                    self.assertEqual(tensor.device, torch.device(home))
                                    self.assertTrue(torch.equal(tensor.cpu(), getattr(ref, attr)), (attr, dtype))
                    self.assertEqual((encoder.used, encoder.paged), (4, 2), encoder.misses)
                    self.assertEqual(encoder.uploads is not None, bool(available))
                    self.assertTrue(torch.equal(cpu_seed, torch.random.get_rng_state()))
                    self.assertTrue(torch.equal(cuda_seed, torch.cuda.get_rng_state(self.device)))
                self.assertTrue(torch.equal(data, original))
        stream.synchronize()

    def test_portable_codes_match_native_even_for_negative_zero_and_halfway_values(self):
        from lp_trainer.models.nvfp4_load import _matches
        from lp_trainer.models.nvfp4_load_source import source

        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("E4M3 conversion requires SM89")
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            code = source(dtype == torch.bfloat16, dtype == torch.float32, False)
            self.assertTrue(_matches(lc.compile_kernel(code, "lp_nv4_pack"), dtype, self.device))
