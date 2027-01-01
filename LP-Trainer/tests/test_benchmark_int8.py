"""The opt-in synthetic benchmark must work without user files or a training run."""

import contextlib
import io
import os
import unittest
from unittest.mock import patch

import torch

from tools import benchmark_int8


class BenchmarkTests(unittest.TestCase):
    def test_defaults_and_index_limits(self):
        opts = benchmark_int8.options([])
        self.assertEqual((opts.rows, opts.width, opts.out, opts.rank), (4251, 3072, 3072, 32))
        for args in (["--rank", "0"], ["--rank", "4096"], ["--runs", "-1"],
                     ["--rows", "99999999"], ["--rotation", "128"], ["--compare-adapter"],
                     ["--compare-stream"], ["--compare-dx", "auto", "--compare-stream"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                benchmark_int8.options(args)

    def test_missing_cuda_rejected_before_allocation(self):
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            benchmark_int8.measure(benchmark_int8.options([]))

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
    def test_streamed_moss_and_rotated_adapter_are_both_observed(self):
        from lp_trainer.kernels import gemm_order, hardware
        device = torch.device("cuda", torch.cuda.current_device())
        if (not hardware.tuned_moss(torch.cuda.get_device_capability(device))
                or not gemm_order.gradient_rows(gemm_order.hardware(device))):
            self.skipTest("requires a calibrated row layout")
        opts = benchmark_int8.options(["--compare-dx", "auto", "--compare-stream", "--out", "16384",
                                       "--rows", "3585", "--warmup", "1", "--runs", "2"])
        result = benchmark_int8.measure(opts)
        self.assertTrue(result["exact"])
        self.assertGreater(result["streamed"], 0)
        self.assertEqual(result["streamed"], result["direct"]["used"])
        self.assertEqual(result["streamed"], result["adapter_input"]["used"])

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
    def test_direct_comparison_checks_adapter_gradients_before_timing(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("native CUDA SM80+ required")
        opts = benchmark_int8.options(["--compare-dx", "auto", "--gemm", "fused", "--rotation", "0",
                                       "--rows", "517", "--warmup", "1", "--runs", "2"])
        result = benchmark_int8.measure(opts)
        self.assertTrue(result["exact"])
        self.assertGreater(result["direct"]["used"], 0)
        self.assertEqual(result["direct"]["used"], result["direct"]["calls"])
        self.assertGreater(result["adapter_dx"]["calls"], 0)
        self.assertEqual(set(result["peak_mib"]), {"previous", "direct"})

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
    def test_same_tensors_and_no_rng_changes(self):
        if torch.version.hip or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("native CUDA SM80+ required")
        device = torch.device("cuda", torch.cuda.current_device())
        if not benchmark_int8.cuda_ops.build_kernels(device, True, lambda *a, **k: None):
            self.skipTest("NVRTC unavailable")
        old = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        result = benchmark_int8.measure(benchmark_int8.options(["--rows", "65", "--warmup", "1", "--runs", "3"]))
        self.assertTrue(torch.equal(old[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(old[1], torch.cuda.get_rng_state(device)))
        base, auto, exp = result["results"]
        self.assertEqual([item["kernel_mode"] for item in result["results"]], ["legacy", "auto", "experimental"])
        self.assertEqual(base["events"], [])
        self.assertEqual(max(base["relative_l2"].values()), 0.)
        self.assertLess(max(auto["relative_l2"].values()), 0.004)
        for item in (base, auto, exp):
            self.assertGreater(item["median_us"], 0.)

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "opt-in CUDA checks")
    def test_adapter_comparison_exercises_all_three_variants(self):
        if torch.version.hip or torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("measured adapter policy requires SM120")
        before = torch.cuda.get_rng_state()
        for rotation, mode in ((0, "auto"), (256, "auto"), (256, "experimental")):
            with self.subTest(rotation=rotation, mode=mode):
                opts = benchmark_int8.options(["--compare-dx", mode, "--compare-adapter",
                                               "--rotation", str(rotation), "--rows", "4217", "--width", "8192",
                                               "--rank", "32", "--warmup", "1", "--runs", "1"])
                report = benchmark_int8.measure(opts)
                fused = report["adapter_input"]
                self.assertTrue(report["exact"])
                self.assertGreater(fused["used"], 0)
                self.assertEqual(fused["used"], fused["calls"])
                self.assertEqual(fused["rotated"], fused["calls"] if rotation else 0)
        self.assertTrue(torch.equal(before, torch.cuda.get_rng_state()))
