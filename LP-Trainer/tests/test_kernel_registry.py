import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lp_trainer.kernels.profile import StepProfile
from lp_trainer.kernels.registry import allows, candidates, describe
from lp_trainer.kernels.validation import Dispatch


class RegistryTests(unittest.TestCase):
    def test_nvfp4_needs_group_scales_but_not_native_fp4_arithmetic(self):
        runtime = dict(device="cuda", compute_mode="fast_bf16", base_storage="native")
        cfg = dict(runtime=runtime, training={})
        empty = candidates(cfg, {"quantization": {}}, capability=(8, 0))
        self.assertEqual(empty["nvfp4_decode"], "no_nvfp4")
        part = {"quantization": {"projection": {"format": "nvfp4"}}}
        states = candidates(cfg, part, capability=(8, 0))
        self.assertEqual(states["nvfp4_decode"], "candidate")
        self.assertEqual(states["weight_prefetch"], "packed_prefetch")
        self.assertNotEqual(states["nvfp4_backward"], "candidate")

    def test_fp8_is_explicit_and_does_not_require_the_optional_decoder(self):
        from lp_trainer.kernels.hardware import fp8_gemm

        r = dict(device="cuda", compute_mode="fast_bf16", base_storage="fp8")
        cfg = dict(runtime=r, training={})
        part = {"projection_formats": {"BF16": 1, "INT8": 2}, "quantization": {}}
        self.assertEqual(candidates(cfg, part)["fp8_gemm"], "disabled")
        r.update(fp8_gemm="forward", fp8_decode="legacy")
        self.assertFalse(fp8_gemm((8, 6)))
        self.assertTrue(fp8_gemm((8, 9)))
        self.assertEqual(candidates(cfg, part, capability=(8, 6))["fp8_gemm"], "device")
        self.assertEqual(candidates(cfg, part, capability=(8, 9))["fp8_gemm"], "candidate")
        self.assertEqual(candidates(cfg, part)["fp8_decode"], "disabled")
        r["base_storage"] = "native"
        self.assertEqual(candidates(cfg, part)["fp8_gemm"], "no_fp8")
        part["projection_formats"]["FP8 E5M2"] = 1
        self.assertEqual(candidates(cfg, part)["fp8_gemm"], "candidate")
        r["base_storage"] = "fp8"
        part["projection_formats"] = {"INT8": 2}
        self.assertEqual(candidates(cfg, part)["fp8_gemm"], "no_fp8")

    def test_chunk_limit_only_displaces_gate_cache_if_rows_exceed_it(self):
        cfg = dict(runtime=dict(device="cuda", compute_mode="fast_int8", ffn_chunk_rows=2048),
                   components=dict(adapter="lora"), training=dict(gradient_checkpointing=True))
        for rows in (2047, 2048, 2049):
            with self.subTest(rows=rows):
                states = candidates(cfg, resources={"microbatch_token_rows": rows})
                self.assertEqual(states["ffn_chunks"], "within_limit" if rows <= 2048 else "candidate")
                self.assertEqual(states["ffn_gate"], "candidate" if rows <= 2048 else "chunked")

    def test_headers_narrow_estimates_without_changing_switches_or_weights(self):
        runtime = dict(device="cuda", compute_mode="fast_int8", base_storage="int8")
        cfg = dict(runtime=runtime, training=dict(optimizer="adamw"))
        self.assertEqual(candidates(cfg)["convrot"], "candidate")
        part = dict(quantization={})
        self.assertEqual(candidates(cfg, part)["convrot"], "unrotated")
        layout = dict(format="int8_tensorwise", rotation=0, shape=[3072, 3072])
        part["quantization"]["attn.weight"] = layout
        self.assertEqual(candidates(cfg, part)["convrot"], "unrotated")
        layout["rotation"] = 64
        self.assertEqual(candidates(cfg, part)["convrot"], "unsupported")
        layout.update(rotation=256, shape=[3072, 2048])
        self.assertEqual(candidates(cfg, part)["convrot"], "unsupported")
        layout["shape"] = [3072, 3072]
        self.assertEqual(candidates(cfg, part)["convrot"], "candidate")
        runtime.update(convrot="legacy")
        self.assertEqual(candidates(cfg, part)["convrot"], "disabled")
        self.assertEqual(candidates(cfg, part)["int8_decode"], "candidate")
        runtime.update(compute_mode="fast_bf16", base_storage="native")
        self.assertEqual(candidates(cfg, part)["fp8_decode"], "no_fp8")
        layout.update(format="float8_e4m3fn", rotation=0)
        self.assertEqual(candidates(cfg, part)["fp8_decode"], "candidate")
        runtime.update(base_storage="fp8", kernel_mode="legacy")
        self.assertEqual(candidates(cfg, dict(quantization={}))["fp8_decode"], "candidate")
        encoded = dict(quantization={"a": dict(format="int8_tensorwise")}, projection_formats={"INT8": 10})
        self.assertEqual(candidates(cfg, encoded)["fp8_decode"], "no_fp8")
        encoded["projection_formats"]["BF16"] = 1
        self.assertEqual(candidates(cfg, encoded)["fp8_decode"], "candidate")
        encoded["projection_formats"] = {"FP8 E5M2": 10}
        encoded["quantization"]["a"]["format"] = "float8_e5m2"
        runtime.update(base_storage="native")
        self.assertEqual(candidates(cfg, encoded)["fp8_decode"], "candidate")
        self.assertEqual(candidates(cfg)["adamw_update"], "candidate")
        runtime["fp8_decode"] = "legacy"
        cfg["training"]["adamw_update"] = "legacy"
        self.assertEqual(candidates(cfg, part)["fp8_decode"], "disabled")
        self.assertEqual(candidates(cfg)["adamw_update"], "disabled")

    def test_lokr_projection_and_gate_dependencies(self):
        cfg = dict(runtime=dict(compute_mode="fast_int8", device="cuda", lokr_mix="legacy"),
                   training=dict(gradient_checkpointing=True), components=dict(adapter="lokr"),
                   lokr=dict(rank=32, factor=8))
        self.assertEqual(candidates(cfg)["lokr_mix"], "disabled")
        self.assertEqual(candidates(cfg)["lokr_projection"], "candidate")
        self.assertEqual(candidates(cfg)["ffn_gate"], "candidate")
        cfg["lokr"]["rank"] = 48
        self.assertEqual(candidates(cfg)["ffn_gate"], "cache_shape")
        cfg["lokr"].update(rank=32, targets="attn")
        self.assertEqual(candidates(cfg)["ffn_gate"], "targets")
        cfg["runtime"].update(int8_gemm="legacy", lokr_mix="auto")
        self.assertEqual(candidates(cfg)["lokr_mix"], "candidate")
        self.assertEqual(candidates(cfg)["lokr_projection"], "gemm_disabled")
        self.assertEqual(candidates(cfg)["ffn_gate"], "forward_disabled")

    def test_capabilities_are_not_measured_launches(self):
        runtime = dict(device="cuda", compute_mode="fast_int8")
        cfg = dict(runtime=runtime, components=dict(base_model="anima", adapter="lora"),
                   training=dict(optimizer="muon"))
        self.assertEqual(describe(cfg)["ffn_gate"], "model")
        self.assertEqual(describe(cfg)["norm_rope"], "candidate")
        cfg["components"].update(base_model="moss_image_sft", adapter="lokr")
        self.assertFalse(allows(cfg, "lora_forward"))
        self.assertTrue(allows(cfg, "int8_decode"))
        runtime["kernel_mode"] = "legacy"
        self.assertFalse(allows(cfg, "int8_decode"))
        runtime["device"] = "cpu"
        self.assertEqual(set(describe(cfg).values()), {"cpu"})

    def test_dispatch_remembers_failures_and_has_a_limit(self):
        a, b = Dispatch(2), Dispatch()
        self.assertTrue(a.accept((1,), lambda: True))
        self.assertFalse(a.accept((2,), lambda: False))
        self.assertFalse(a.accept((2,), lambda: self.fail("repeated")))
        self.assertFalse(a.accept((3,), lambda: self.fail("unbounded")))
        a.skip("rank")
        self.assertEqual(a.summary(), {"signatures": 2, "calls": 5, "used": 1,
                                        "fallbacks": {"mismatch": 2, "limit": 1, "rank": 1}})
        self.assertTrue(b.accept((2,), lambda: True))
        with self.assertRaises(RuntimeError):
            b.accept((9,), lambda: (_ for _ in ()).throw(RuntimeError("kernel")))

    @patch.dict("os.environ", {"LP_KERNEL_PROFILE": "0"})
    def test_profile_is_opt_in_and_aggregates_microbatches_per_update(self):
        cpu = SimpleNamespace(type="cpu")
        self.assertIsNone(StepProfile.optional({}, cpu))
        p = StepProfile(cpu, steps=1)
        self.assertIsNone(p.begin(warmup=True))
        with patch("time.perf_counter", side_effect=[0., .001, .004, .006, .011, .012]):
            self.assertIs(p.begin(), p)
            for name in ("forward", "backward", "forward", "backward"):
                p.mark(name)
            p.end()
            self.assertIsNone(p.begin())
        result = p.report()
        self.assertEqual(result["mean_ms"], {"forward": 3., "backward": 8., "ema": 1.})
        self.assertEqual(result["skipped"], 1)
        self.assertEqual(result["updates"], 1)
        self.assertEqual(p.report(), result)

    def test_partial_reports_are_bounded_and_keep_the_final_average(self):
        p = StepProfile(SimpleNamespace(type="cpu"))
        counts = []
        with patch("time.perf_counter", side_effect=[i * .001 for i in range(96)]):
            for _ in range(32):
                p.begin()
                p.mark("forward")
                self.assertIsNone(p.preview())
                p.end(ema=False)
                if preview := p.preview():
                    counts.append(preview["updates"])
                self.assertIsNone(p.preview())
        self.assertEqual(counts, [1, 4, 16, 32])
        self.assertEqual(p.report()["mean_ms"], {"forward": 1., "finish": 1.})

    def test_preview_does_not_wait_for_cuda_or_publish_incomplete_samples(self):
        from unittest.mock import Mock

        p = StepProfile(SimpleNamespace(type="cuda"))
        start, end = Mock(), Mock()
        start.elapsed_time.return_value = 3.5
        end.query.side_effect = [False, True, True]
        p.intervals = [("backward", start, end)]
        p.samples = 1
        self.assertIsNone(p.preview())
        start.elapsed_time.assert_not_called()
        self.assertEqual(p.preview()["mean_ms"], {"backward": 3.5})
        end.synchronize.assert_not_called()
        p.truncated = True
        self.assertFalse(p.report()["mean_ms"])
