"""Allocator phase boundaries and sparse update diagnostics are independent of CUDA fixtures."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from lp_service.forecasts import phase_peaks
from lp_trainer.files import UserError
from lp_trainer.phase_memory import DevicePeaks, encoding_peaks
from lp_trainer.update_health import UpdateHealth


class TestPhaseMemory(unittest.TestCase):
    def test_cpu_and_probes_keep_existing_peak_counters(self):
        with patch("torch.cuda.reset_peak_memory_stats") as reset:
            for kind, probe in (("cpu", False), ("cuda", True)):
                monitor = DevicePeaks(SimpleNamespace(type=kind), probe=probe)
                monitor.training()
                self.assertEqual(monitor.reading(), {})
                with monitor.during("save"):
                    monitor.training()
                self.assertFalse(monitor.values)
            reset.assert_not_called()

    def test_curve_reads_current_allocator_once_without_touching_peaks(self):
        monitor = DevicePeaks(SimpleNamespace(type="cuda"))
        cuda = monitor.cuda = Mock()
        read = cuda.memory.memory_stats_as_nested_dict
        read.return_value = {k + "_bytes": {"all": {"current": n * 2**20, "peak": 42 * 2**20}}
                             for k, n in [("allocated", 10.5), ("reserved", 24)]}
        self.assertEqual(monitor.reading(), {"allocated_mib": 10.5, "reserved_mib": 24.0})
        read.assert_called_once_with(monitor.device)
        read.return_value = {}
        self.assertEqual(monitor.reading(), {})
        read.side_effect = RuntimeError("unsupported allocator")
        self.assertEqual(monitor.reading(), {})
        cuda.synchronize.assert_not_called()
        cuda.reset_peak_memory_stats.assert_not_called()

    def test_phase_max_and_lifetime_max_are_different(self):
        monitor = DevicePeaks(SimpleNamespace(type="cuda"))
        cuda = monitor.cuda = Mock()
        # The gap between sample and training is deliberately the largest.
        cuda.max_memory_allocated.side_effect = [n * 2**20 for n in (14, 20, 16, 28, 10, 15, 15, 12, 12)]
        cuda.max_memory_reserved.side_effect = [n * 2**20 for n in (18, 21, 22, 36, 15, 17, 17, 24, 24)]
        monitor.training()
        for _ in range(40):
            monitor.training()
        self.assertEqual(cuda.reset_peak_memory_stats.call_count, 1)
        with monitor.during("sample"), monitor.during("sample"):
            pass
        monitor.training()
        with monitor.during("sample"):
            pass
        with monitor.during("save"):
            pass
        with patch("lp_trainer.phase_memory.peak", return_value={"peak_process_mib": 49}):
            result = monitor.summary()
        self.assertEqual(result["phase_setup_allocated_mib"], 14)
        self.assertEqual(result["phase_train_reserved_mib"], 21)
        self.assertEqual(result["phase_sample_reserved_mib"], 22)
        self.assertEqual(result["phase_save_reserved_mib"], 24)
        self.assertEqual(result["peak_allocated_mib"], 28)
        self.assertEqual(result["peak_reserved_mib"], 36)
        self.assertEqual(result["peak_process_mib"], 49)
        self.assertNotIn("phase_validation_reserved_mib", result)
        cuda.synchronize.assert_not_called()

    def test_encoding_cache_hits_and_invalid_values_are_not_peaks(self):
        item = dict(stage="cache-latents", encoding_device="cuda", status="completed",
                    peak_allocated_mib=125, peak_reserved_mib=225)
        self.assertEqual(encoding_peaks(item), {"phase_latents_allocated_mib": 125,
                                                "phase_latents_reserved_mib": 225})
        for changes in (dict(encoding_device=None), dict(status="stopped"), dict(peak_allocated_mib=True),
                        dict(stage="train"), dict(peak_reserved_mib=100), dict(peak_reserved_mib=float("nan"))):
            self.assertEqual(encoding_peaks(item | changes), {})

    def test_preview_and_save_peaks_only_match_compatible_records(self):
        sample = dict(prompts=["one"], width=512, height=1024, guidance=1)
        cfg = dict(runtime={"device": "cuda"}, sample=sample, training={}, output={})
        counts = dict(images=1, states=1, validation=0)
        metrics = {f"phase_{name}_reserved_mib": 50 for name in ("setup", "validation", "save", "train", "sample")}
        row = dict(config=cfg, states=1, interactive=False, images=2, metrics=metrics)
        similar = row | {"metrics": {"phase_train_reserved_mib": 104, "phase_text_reserved_mib": -30}}
        result = phase_peaks(cfg, [row, similar], counts)
        self.assertEqual(result, dict(setup=50, train=104, save=50, sample=50))
        for other in (row | {"interactive": True}, row | {"images": 0},
                      row | {"metrics": metrics | {"sample_errors": 1}},
                      row | {"config": cfg | {"sample": sample | {"guidance": 5}}},
                      row | {"config": cfg | {"sample": sample | {"width": 1024, "height": 512}}}):
            self.assertNotIn("sample", phase_peaks(cfg, [other], counts))
        self.assertNotIn("save", phase_peaks(cfg, [row], counts | {"states": 0}))
        self.assertFalse(phase_peaks(cfg | {"runtime": {"device": "cpu"}}, [row], counts))


class TestUpdateHealth(unittest.TestCase):
    def setUp(self):
        self.emit = Mock()
        self.health = UpdateHealth(self.emit)
        self.p = torch.zeros(20, 2000)
        self.health.stage({"up": self.p}, 1)

    def test_sparse_after_success_does_not_change_rng_or_clone_full_params(self):
        rng = torch.get_rng_state().clone()
        for step in range(1, 132):
            self.health.before(step, 0.1)
            self.p.add_(1)
            self.health.after(step, 1)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(self.health.summary()["update_checks"], 2)
        self.assertEqual(self.health.summary()["update_changes"], 2)
        self.emit.assert_not_called()
        large = {str(n): self.p.T for n in range(8000)}
        self.health.stage(large, 133)
        self.health.before(133, .1)
        self.assertLessEqual(self.health.previous.numel(), 1024)

    def test_zero_gradient_and_unchanged_values_are_separate(self):
        for step in range(1, 5):
            self.health.before(step, 0.1)
            self.health.after(step, 0)
        self.emit.assert_called_once()
        self.assertIn("梯度为零", self.emit.call_args.kwargs["message"])
        self.assertEqual(self.health.summary()["zero_grad_streak"], 4)
        self.assertEqual(self.health.summary()["unchanged_streak"], 0)
        self.health.stage({"down": self.p}, 5)
        for step in range(5, 9):
            self.health.before(step, .1 if step > 5 else 0)
            self.health.after(step, 1)
        self.assertEqual(self.emit.call_count, 2)
        self.assertIn("抽查", self.emit.call_args.kwargs["message"])
        self.assertEqual(self.health.summary()["unchanged_streak"], 3)
        self.assertEqual(self.health.summary()["update_changes"], 0)

    def test_reset_at_stage_and_nonfinite(self):
        self.health.before(1, 0.1)
        self.health.after(1, 1)
        self.health.stage({"p": self.p}, 2)
        self.assertEqual(self.health.same, 0)
        self.health.before(2, .1)
        self.p[0, 0] = float("nan")
        with self.assertRaisesRegex(UserError, "非有限"):
            self.health.after(2, 1)
