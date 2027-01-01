import json
import tempfile
import unittest
from pathlib import Path

from tools.measure_speed import summarize


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.report = dict(run_id="one", status="completed", step=13, updated=3, trained_examples=5,
                           update_seconds=6.0, seconds=12.0, setup_seconds=1.0,
                           save_seconds=3.0, preview_seconds=2.0)
        self.events = [dict(run_id="one", event="training", compute_mode="fast_int8", offloaded=12)]
        for step, elapsed in [(11, 4.0), (12, 1.0), (13, 1.0)]:
            self.events.append(dict(run_id="one", event="progress", epoch=2 if step == 13 else 1,
                                    step=step, examples=1 if step == 12 else 2, update_seconds=elapsed))

    def measure(self, warmup=1):
        (self.folder / "result.json").write_text(json.dumps(self.report), encoding="utf8")
        (self.folder / "events.jsonl").write_text("\n".join(map(json.dumps, self.events)), encoding="utf8")
        return summarize(self.folder, warmup)

    def test_slider_units_do_not_count_teacher_passes_or_pairs_as_individual_images(self):
        for mode, unit, images in (("paired", "pair", 1.66667), ("text", "noise", None), ("off", "image", .83333)):
            self.events[0]["slider_mode"] = mode
            stats = self.measure()
            self.assertEqual((stats["example_unit"], stats["examples_s"], stats["images_s"]), (unit, .83333, images))

    def test_profile_and_decisions_are_independent_of_throughput(self):
        for key, data in (("kernel_plan", {"candidates": {"int8_decode": "candidate"}}),
                          ("kernel_profile", {"updates": 2, "clock": "cuda", "mean_ms": {"optimizer": 6.}}),
                          ("kernel_dispatch", {"operators": {"lora_backward": {"used": 2}}})):
            self.events.append(dict(run_id="one", event=key, **data))
            self.assertEqual(self.measure()["kernels"][key], data)
        self.assertEqual(self.measure()["update_it_s"], 0.5)

    def test_resume_excludes_old_steps_and_counts_actual_examples(self):
        result = self.measure()
        self.assertEqual(result["mode"], "fast_int8")
        self.assertEqual(result["update_it_s"], 0.5)
        self.assertEqual(result["steady_it_s"], 1.0)
        self.assertEqual(result["epoch_it_s"], {1: 0.4, 2: 1.0})
        self.assertEqual(result["train_stage_it_s"], 0.25)
        self.assertEqual(result["images_s"], 0.83333)
        self.assertIsNone(self.measure(3)["steady_it_s"])
        self.assertEqual(self.measure(0)["steady_it_s"], 0.5)

    def test_microbatches_are_not_optimizer_steps_and_validation_time_is_separate(self):
        old = self.measure()
        self.assertIsNone(old["microbatch_counts"])
        self.assertEqual(old["validation_seconds"], 0.)
        counts = [{"size": 1, "batches": 3}, {"size": 2, "batches": 1}]
        self.report.update(microbatch_counts=counts, seconds=13.5, validation_seconds=1.5)
        result = self.measure()
        self.assertEqual(result["microbatch_counts"], counts)
        self.assertEqual(result["validation_seconds"], 1.5)
        self.assertEqual(result["update_it_s"], .5)
        for bad in ([], [{"size": 5, "batches": 1}], [{"size": True, "batches": 5}],
                    [{"size": 1, "batches": 2}, {"size": 1, "batches": 3}]):
            self.report.update(microbatch_counts=bad)
            with self.assertRaisesRegex(ValueError, "微批统计"):
                self.measure()
        self.report.update(microbatch_counts=counts, validation_seconds=float("nan"))
        with self.assertRaisesRegex(ValueError, "验证耗时"):
            self.measure()

    def test_host_staging_is_separate_from_measured_device_peaks(self):
        previous = self.measure()
        self.assertFalse(previous["low_vram"])
        self.assertEqual(previous["host_buffers"], {})
        self.report.update(peak_process_mib=9500, peak_allocated_mib=800, peak_reserved_mib=1300)
        self.events.insert(0, dict(run_id="one", event="low_vram", pinned_bytes=0, projections=28,
                                   pin_checkpoints=False, optimizer_host_bytes=2**26))
        report = self.measure()
        self.assertTrue(report["low_vram"])
        self.assertEqual(report["host_buffers"]["pinned_bytes"], 0)
        self.assertEqual(report["host_buffers"]["optimizer_host_bytes"], 2**26)
        self.assertEqual(report["peak_process_mib"], 9500)
        self.assertEqual(report["peak_allocated_mib"], 800)
        self.assertEqual(report["peak_reserved_mib"], 1300)

    def test_kernel_policy_and_registered_operators_are_reported_separately(self):
        old = self.measure()
        self.assertIsNone(old["kernel_mode"])
        self.assertEqual(old["kernels"], {})
        self.assertIsNone(old["peak_reserved_mib"])
        self.report.update(peak_allocated_mib=1300, peak_reserved_mib=1600)
        self.events[0]["kernel_mode"] = "experimental"
        self.events.insert(0, dict(run_id="one", event="int8_kernels", vector_decode=True,
                                   vector_gradient=True, convrot_projections=8))
        self.events.insert(0, dict(run_id="one", event="moss_ffn", cached_gates=8, split_down=12))
        self.events.insert(0, dict(run_id="one", event="lora_up", projections=4, ranks=[16, 32]))
        self.events.insert(0, dict(run_id="one", event="norm_rope", head_width=128))
        self.events.append(dict(run_id="one", event="nvfp4_backward", projections=252))
        self.events.append(dict(run_id="one", event="acceleration", retained_projections=16))
        self.events.append(dict(run_id="one", event="kernel_profile", overlapped_ema_steps=2))
        self.events.append(dict(run_id="one", event="lora_up_fallback", rank=16, rows=4269, columns=6144))
        self.events.append(dict(run_id="one", event="lora_up_summary", decisions=5, fused_calls=6, fallback_calls=2))
        result = self.measure()
        self.assertEqual(result["kernel_mode"], "experimental")
        self.assertEqual((result["peak_allocated_mib"], result["peak_reserved_mib"]), (1300, 1600))
        self.assertTrue(result["kernels"]["int8_kernels"]["vector_gradient"])
        self.assertEqual(result["kernels"]["nvfp4_backward"], {"projections": 252})
        self.assertEqual(result["kernels"]["acceleration"]["retained_projections"], 16)
        self.assertEqual(result["kernels"]["kernel_profile"]["overlapped_ema_steps"], 2)
        self.assertEqual(result["kernels"]["moss_ffn"], {"cached_gates": 8, "split_down": 12})
        self.assertEqual(result["kernels"]["lora_up_summary"], dict(decisions=5, fused_calls=6, fallback_calls=2))
        self.assertEqual(result["kernels"]["int8_kernels"], dict(vector_decode=True, vector_gradient=True,
                                                                  convrot_projections=8))
        self.assertEqual(result["kernels"]["lora_up"], dict(projections=4, ranks=[16, 32]))
        self.assertEqual(result["kernels"]["norm_rope"], dict(head_width=128))

    def test_damaged_history_is_not_a_benchmark(self):
        for changes in ({"run_id": "other"}, {"step": 9}, {"update_seconds": 4}, {"examples": 99}):
            old = self.events[-1]
            self.events[-1] = {**old, **changes}
            with self.assertRaises(ValueError):
                self.measure()
            self.events[-1] = old
