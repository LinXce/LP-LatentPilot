"""Verify planning decisions and telemetry without reserving GPU memory."""

import copy
import unittest
from unittest.mock import patch

import torch

from lp_trainer.components import registry
from lp_trainer.components.moss_image.memory import estimate, place
from lp_trainer.models.quant import FrozenProjection
from lp_trainer.runtime import Meter, peak
from tests.fixtures import DIT

PART = {"config": DIT}
SAMPLES = [{"bucket": [512, 512], "repeats": 1}, {"bucket": [512, 256], "repeats": 2}]
CFG = {
    "runtime": {"device": "cuda", "base_storage": "native", "activation_offload": False,
                "train_reserve_gib": 1, "offload_blocks": 0, "auto_offload": True},
    "training": {"precision": "bf16", "batch_size": 4, "optimizer": "adamw",
                 "gradient_checkpointing": True, "ema_window": 0.5, "ema_device": "cpu"},
}


class ResourceTests(unittest.TestCase):
    def test_compressed_muon_pages_include_each_matrix_tail(self):
        selected = registry.REGISTRY.resolve({}, adapter="lora")
        layout = {str(i): (65, 65) for i in range(5)}
        for batched in (False, True):
            with self.subTest(batched=batched):
                config = {**CFG, "runtime": dict(CFG["runtime"], low_vram=True), "lora": {"rank": 3},
                          "training": dict(CFG["training"], optimizer="muon", muon_batch=batched,
                                           muon_momentum_precision="int8")}
                plan = selected.estimate(config, {"transformer": PART}, SAMPLES, layout)
                # The two transposed shapes do not share a batch or a tail scale.
                weight, slots = 4 * 195, 195 + 4 * 7
                batch = 5 if batched else 1
                self.assertEqual(plan["optimizer_host_bytes"], 10 * slots)
                self.assertEqual(plan["update_batch_bytes"], batch * weight)
                self.assertEqual(plan["training_device_bytes"], 10 * weight + batch * (weight + slots))

    def test_compact_update_window_accounts_for_unsplittable_matrices(self):
        runtime = {**CFG["runtime"], "low_vram": True}
        for method, options, layout, expected in (
            ("lora", {"rank": 64}, {str(i): (4096, 16384) for i in range(60)}, 8 * 2**20),
            ("lora", {"rank": 256}, {"big": (4096, 16384)}, 16 * 2**20),
            ("lokr", {"rank": 0, "factor": 2}, {"big": (3072, 16384)}, 48 * 2**20),
            ("lokr", {"rank": 4, "factor": 4}, {"small": (64, 32)}, 4 * (16 + 4 * 24)),
        ):
            with self.subTest(method=method, rank=options["rank"]):
                selected = registry.REGISTRY.resolve({}, adapter=method)
                cfg = {**CFG, "runtime": runtime, method: options}
                plan = selected.estimate(cfg, {"transformer": PART}, SAMPLES, layout)
                self.assertEqual(plan["update_batch_bytes"], expected)
                self.assertEqual(plan["persistent_training_bytes"], plan["trainable_bytes"])
                self.assertEqual(plan["training_device_bytes"], plan["trainable_bytes"] + 3 * expected)
                self.assertEqual(plan["optimizer_host_bytes"], 2 * plan["trainable_bytes"])
                self.assertEqual(plan["estimated_device_bytes"], plan["reserve_bytes"] + plan["fixed_bytes"])
                self.assertGreaterEqual(plan["reserve_bytes"], plan["training_device_bytes"])

    def test_adapter_and_optimizer_sizes(self):
        for method, options, count in (("lora", {"rank": 4}, 384),
                                       ("lokr", {"rank": 2, "factor": 4}, 64),
                                       ("lokr", {"rank": 0, "factor": 4}, 144)):
            selected = registry.REGISTRY.resolve({}, adapter=method)
            plan = selected.estimate({**CFG, method: options}, {"transformer": PART},
                                     SAMPLES, {"a": (64, 32)})
            self.assertEqual(plan["trainable"], count)
            self.assertEqual(plan["trainable_bytes"], 4 * count)
            self.assertEqual(plan["optimizer_bytes"], 8 * count)
            self.assertEqual(plan["training_device_bytes"], 16 * count)
            self.assertEqual(plan["ema_bytes"], 4 * count)
            self.assertIsNone(plan["max_text_tokens"])
        cfg = copy.deepcopy(CFG)
        cfg["training"].update(optimizer="lion", ema_device="device")
        actual = estimate(cfg, PART, SAMPLES, 100, 4097, 16)
        self.assertEqual(actual["optimizer_bytes"], 400)
        self.assertEqual(actual["training_device_bytes"], 1600)
        self.assertEqual(actual["microbatch_token_rows"], 2 * (512 + 4097))

    def test_offload_respects_floor_free_memory_and_actual_buckets(self):
        cfg = copy.deepcopy(CFG)
        cfg["runtime"]["offload_blocks"] = 1
        plan = estimate(cfg, PART, SAMPLES, 500, 8192, 16)
        runtime = cfg["runtime"]
        total = plan["estimated_device_bytes"]
        self.assertEqual(place(plan, runtime, total), (1, total))
        self.assertEqual(place(plan, runtime, total - 1), (2, total - plan["layer_bytes"][1]))
        self.assertEqual(place(plan, runtime, 0)[0], DIT["num_layers"])
        self.assertEqual(place(plan, {**runtime, "auto_offload": False}, 0), (1, total))
        self.assertEqual(place(plan, runtime, None), (1, total))
        runtime.update(activation_offload=True)
        paged = estimate(cfg, PART, SAMPLES, 500, 8192, 16)
        self.assertGreater(paged["checkpoint_host_bytes"], 0)
        self.assertEqual(plan["activation_device_bytes"], paged["checkpoint_host_bytes"])
        self.assertEqual(paged["activation_device_bytes"], 0)

    def test_split_residual_budget_on_both_devices(self):
        cfg = copy.deepcopy(CFG)
        rt = cfg["runtime"]
        rt.update(compute_mode="fast_bf16", ffn_chunk_rows=0)
        ref = estimate(cfg, PART, SAMPLES, 500, 8192, 16)
        rt["ffn_chunk_rows"] = ref["microbatch_token_rows"]
        self.assertEqual(estimate(cfg, PART, SAMPLES, 500, 8192, 16), ref)
        rt["ffn_chunk_rows"] -= 1
        doubled = 2 * ref["activation_device_bytes"]
        self.assertEqual(estimate(cfg, PART, SAMPLES, 500, 8192, 16)["activation_device_bytes"], doubled)
        for low in (False, True):
            rt.update(activation_offload=True, low_vram=low)
            plan = estimate(cfg, PART, SAMPLES, 500, 8192, 16)
            self.assertEqual(plan["activation_device_bytes"], 0)
            self.assertEqual(plan["checkpoint_host_bytes"], doubled)

    def test_partial_qkv_quantization_and_large_adapter(self):
        floating = estimate(CFG, PART, SAMPLES, 1, 1, 16)
        qkv = {"model.diffusion_model.layers.0.proj.qkv.weight": {"shape": [96, 32]}}
        mixed = estimate(CFG, {**PART, "quantization": qkv}, SAMPLES, 1, 1, 16)
        self.assertLess(mixed["layer_bytes"][0], floating["layer_bytes"][0])
        self.assertEqual(mixed["layer_bytes"][1], floating["layer_bytes"][1])
        large = estimate(CFG, PART, SAMPLES, 100_000_000, 8192, 16)
        self.assertGreater(large["reserve_bytes"], 2**30)

    def test_dequantization_never_modifies_original_or_scales(self):
        for dtype in (torch.int8, torch.float32):
            raw = torch.randint(-127, 128, (20, 30)).to(dtype)
            scale = torch.rand(20, 1)
            old = raw.clone()
            unit = FrozenProjection(raw, scale=scale)
            for target in (torch.float32, torch.bfloat16):
                self.assertTrue(torch.equal(unit.matrix("cpu", target), (old.float() * scale).to(target)))
                self.assertTrue(torch.equal(raw, old))

    def test_run_means_do_not_reset_at_the_rolling_rate_window(self):
        meter = Meter()
        self.assertIsNone(meter.average_loss)
        with patch("lp_trainer.runtime.time.perf_counter", return_value=50.):
            meter.update(40., 21, 1, loss=1.)
            for _ in range(20):
                stats = meter.update(48., 3, 2, loss=0.)
        self.assertEqual(stats["average_loss"], 1/21)
        self.assertEqual(stats["total_update_seconds"], 50.)
        self.assertEqual(stats["it_per_sec"], 0.5)
        self.assertEqual(stats["eta_seconds"], 6.)

    def test_rates_count_real_examples_and_ignore_gaps(self):
        meter = Meter()
        with patch("lp_trainer.runtime.time.perf_counter", side_effect=[12., 43.]):
            first = meter.update(10., 3, 4)
            second = meter.update(41., 2, 1)
        self.assertEqual(first["it_per_sec"], 0.5)
        self.assertEqual(first["images_per_sec"], 2.)
        self.assertEqual(second["images_per_sec"], 1.25)
        self.assertEqual(second["eta_seconds"], 4.)
        self.assertEqual((meter.elapsed, meter.examples), (4., 5))
        with patch("lp_trainer.runtime._working_set", side_effect=OSError("not available")):
            self.assertEqual(peak(None), {})
