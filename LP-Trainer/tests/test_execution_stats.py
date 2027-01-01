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
    def test_lokr_residual_counts_and_profile_fields_have_independent_denominators(self):
        keys = ("lora_forward", "lokr_projection", "norm_rope", "fp8_decode", "int8_decode",
                "adamw_update", "ffn_chunks", "ffn_gate")
        records = {name: dict(used=i, calls=i + 1) for i, name in enumerate(keys, start=1)}
        records["lokr_mix"] = dict(used=8, calls=12, fused_projections=9)
        metrics = dispatch_metrics(records)
        self.assertEqual(metrics["op_lokr_projections"], 2)
        for key, record in records.items():
            self.assertEqual(metrics[f"op_{key}_used"], record["used"])
            self.assertEqual(metrics[f"op_{key}_calls"], record["calls"])

    def test_unobserved_candidates_are_not_reported_as_hits(self):
        from lp_trainer.kernels.reporting import emit_dispatch

        events = []
        run = SimpleNamespace(emit=lambda name, **data: events.append((name, data)))
        available = dict(adamw_update="candidate", fp8_decode="candidate", norm_rope="disabled",
                         lokr_mix="candidate", lora_forward="adapter")
        emit_dispatch(run, SimpleNamespace(model=SimpleNamespace()), SimpleNamespace(),
                      SimpleNamespace(param_groups=[{"fused": False}]), None, available, 5)
        self.assertEqual(events, [("kernel_dispatch", dict(operators={}, unused=dict(
            adamw_update="not_observed", fp8_decode="no_fp8", lokr_mix="not_observed")))])

    def test_grouped_gemm_is_separate_from_the_validated_original_order(self):
        nested = dict(used=6, calls=8, fallbacks={"mismatch": 1, "compiler": 1})
        op = dict(used=12, calls=13, grouped=nested, unrelated=dict(used=3, calls=3))
        self.assertEqual(dispatch_metrics({"int8_gemm": op}),
                         dict(op_int8_gemm_used=12, op_int8_gemm_calls=13, op_int8_grouped_used=6,
                              op_int8_grouped_calls=8, op_int8_grouped_mismatch=1))
        op["used"] = 7
        self.assertEqual(dispatch_metrics({"int8_gemm": op}), dict(op_int8_gemm_used=7, op_int8_gemm_calls=13))

    def test_direct_attempts_can_fall_back_to_unfused_blas(self):
        op = dict(used=4, calls=9)
        expected = dict(op_int8_gemm_used=4, op_int8_gemm_calls=9)
        for bad in (None, {"used": True, "calls": 1}, {"used": 5, "calls": 5}, {"used": 3, "calls": 10}):
            self.assertEqual(dispatch_metrics({"int8_gemm": dict(op, direct_input=bad)}), expected)
        op["direct_input"] = dict(used=3, calls=6)
        self.assertEqual(dispatch_metrics({"int8_gemm": op}),
                         dict(expected, op_int8_direct_used=3, op_int8_direct_calls=6))

    def test_adapter_dx_is_a_subset_of_successful_direct_calls(self):
        op = dict(used=8, calls=11, direct_input=dict(used=3, calls=5))
        expected = dispatch_metrics({"int8_gemm": op})
        for invalid in (dict(used=3, calls=4), dict(used=True, calls=2), dict(used=3, calls=2)):
            self.assertEqual(dispatch_metrics({"int8_gemm": dict(op, adapter_input=invalid)}), expected)
        op["adapter_input"] = dict(used=2, calls=3, fallbacks={"mismatch": 1})
        self.assertEqual(dispatch_metrics({"int8_gemm": op}),
                         dict(expected, op_int8_adapter_input_used=2, op_int8_adapter_input_calls=3,
                              op_int8_adapter_input_mismatch=1))

    def test_rotated_dx_is_a_bounded_subset_of_lora_backward(self):
        outer = {"used": 5, "calls": 8}
        expected = {"op_lora_backward_used": 5, "op_lora_backward_calls": 8}
        for bad in (None, [1], {}, {"used": 6, "calls": 8}, {"used": True, "calls": 2},
                    {"used": 4, "calls": 2}, {"used": 0, "calls": 0}):
            self.assertEqual(dispatch_metrics({"lora_backward": dict(outer, nvfp4_inverse=bad)}), expected)
        valid = dict(outer, nvfp4_inverse={"used": 3, "calls": 4})
        self.assertEqual(dispatch_metrics({"lora_backward": valid, "moss_gate": outer}),
                         dict(expected, op_lora_nvfp4_inverse_used=3, op_lora_nvfp4_inverse_calls=4,
                              op_moss_gate_used=5, op_moss_gate_calls=8))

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
        with (patch.object(torch.cuda, "is_initialized", return_value=True) as ready,
              patch.object(torch.cuda, "synchronize") as sync,
              patch.object(torch.cuda, "empty_cache") as gpu,
              patch.object(torch.accelerator, "empty_host_cache", create=True) as host):
            release(False)
            host.assert_not_called()
            gpu.assert_not_called()
            ready.assert_not_called()
            release(True)
            sync.assert_called_once_with()
            gpu.assert_called_once_with()
            host.assert_called_once_with()
            ready.return_value = False
            release(True)
            sync.assert_called_once_with()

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
