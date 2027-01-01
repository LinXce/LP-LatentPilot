"""Execution diagnostics apply to actual calls and never require a GPU during inspection."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lp_trainer.kernels.stats import dispatch_metrics, initial_metrics
from lp_trainer.report import _journal
from lp_trainer.speed_probe import ProbeRun, release


class ExecutionStats(unittest.TestCase):
    def test_incomplete_or_untrusted_counts_do_not_create_metrics(self):
        for invalid in (None, {}, "garbage", []):
            self.assertEqual(dispatch_metrics(invalid), {})
        for hits, calls in ((0, 0), (0, -1), (True, 4), (3, 2), (4, 4.5), (5, 2**53)):
            self.assertEqual(dispatch_metrics({"int8_gemm": {"used": hits, "calls": calls}}), {})
        self.assertEqual(initial_metrics({"prefetched_blocks": -1, "staging": True, "cached_gates": "1"}), {})
        measured = dispatch_metrics({
            "unrelated": {"calls": 5, "used": 3}, "attention": {"observed": {"cudnn": -1, "unknown": 2}},
            "lora_backward": {"calls": 3, "used": 0, "fallbacks": {"mismatch": 6}},
        })
        self.assertEqual(measured, {"op_lora_backward_calls": 3, "op_lora_backward_used": 0})

    def test_prefetch_estimate_requires_an_active_transfer_and_a_valid_plan(self):
        self.assertEqual(initial_metrics({"prefetched_blocks": 0}, 2**32), {})
        blocks = {"prefetched_blocks": 19}
        for raw in (None, False, True, -1, 0, 1.5, "2048", 2**53):
            self.assertNotIn("initial_prefetch_host_mib", initial_metrics(blocks, raw))
        self.assertEqual(initial_metrics(blocks, 2**27 + 1)["initial_prefetch_host_mib"], 129)

    def test_archive_and_speed_probe_share_a_bounded_summary(self):
        start = dict(retained_projections=5, prefetched_blocks=20, cached_gates=14, staging=False)
        operators = dict(int8_gemm=dict(calls=100, used=80, fallbacks={"mismatch": 2, "shape_policy": 18}),
                         lokr_mix=dict(calls=50, used=50, fused_projections=35),
                         attention=dict(observed={"cudnn": 1, "efficient": 2, "unknown": 1}))
        probe = SimpleNamespace(retained=0)
        plan = dict(prefetch_host_bytes=2048 * 2**20)
        ProbeRun.emit(probe, "memory_plan", **plan)
        ProbeRun.emit(probe, "acceleration", **start)
        ProbeRun.emit(probe, "kernel_dispatch", operators=operators)
        with tempfile.TemporaryDirectory() as tmp:
            run = SimpleNamespace(directory=Path(tmp), run_id="ours")
            events = [dict(run_id=run.run_id, event="memory_plan", **plan),
                      dict(run_id="another", event="memory_plan", prefetch_host_bytes=1),
                      dict(run_id=run.run_id, event="acceleration", **start),
                      *(dict(run_id=run.run_id, event="message") for _ in range(1000)),
                      dict(run_id=run.run_id, event="kernel_dispatch", operators=operators),
                      dict(run_id="another", event="kernel_dispatch", operators={})]
            (run.directory / "events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
            result = _journal(run, [], live=False)
        contract = json.loads(Path(__file__).with_name("contract-v1.json").read_bytes())
        self.assertEqual(result["initial"] | result["dispatch"], contract["local_tuning"]["execution"])
        self.assertEqual(result["initial"], probe.initial)
        self.assertEqual(result["dispatch"], dispatch_metrics(probe.operators))
        self.assertEqual(result["initial"]["initial_staging"], 0)
        self.assertEqual(result["initial"]["initial_prefetch_host_mib"], 2048)
        self.assertEqual(result["initial"]["initial_retained_projections"], 5)
        self.assertEqual(result["dispatch"]["op_int8_gemm_mismatch"], 2)
        self.assertEqual(result["dispatch"]["op_lokr_projections"], 35)
        self.assertEqual(result["dispatch"]["attention_probes_efficient"], 2)
        self.assertNotIn("attention_probes_unknown", result["dispatch"])

    def test_speed_trial_releases_host_cache_only_on_cuda(self):
        with (patch.object(torch.cuda, "empty_cache") as gpu,
              patch.object(torch.accelerator, "empty_host_cache", create=True) as host):
            release(False)
            host.assert_not_called()
            gpu.assert_not_called()
            release(True)
            gpu.assert_called_once_with()
            host.assert_called_once_with()

    @unittest.skipUnless(os.getenv("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA opt-in")
    def test_pinned_memory_is_released_without_invalidating_live_buffers(self):
        stats = getattr(torch.cuda.memory, "host_memory_stats", None)
        if not stats or torch.version.hip:
            self.skipTest("CUDA host allocator statistics required")
        torch.cuda.init()  # A host allocation alone does not initialize allocator statistics.
        keep = torch.ones(128, dtype=torch.int32, pin_memory=True)
        release(True)
        live = stats()["allocated_bytes.current"]
        temporary = torch.empty(8 * 2**20, dtype=torch.uint8, pin_memory=True)
        del temporary
        release(True)
        self.assertLessEqual(stats()["allocated_bytes.current"], live)
        self.assertEqual(keep.sum().item(), 128)
