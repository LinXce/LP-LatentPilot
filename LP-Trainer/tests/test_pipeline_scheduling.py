"""Exercise policy changes without requiring a GPU or a model directory."""

import copy
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from lp_trainer.components.adaptive import AdaptiveCache, Retention
from lp_trainer.components.memory import preview_schedule
from lp_trainer.components.memory_pressure import Reading
from lp_trainer.components.pipeline_control import Candidate, PipelineTrial, candidates, create
from lp_trainer.components.pipeline_history import History
from lp_trainer.components.pipeline_plan import select
from lp_trainer.components.scheduling import MIB
from lp_trainer.kernels.profile import TransferProfile


def config(**options):
    return dict(runtime=dict(dict(device="cuda", auto_checkpoint=True, auto_offload=True,
                                  offload_blocks=0, adaptive_cache=True, compute_mode="fast_int8",
                                  activation_offload=False), **options),
                training={"gradient_checkpointing": True})


def plan():
    return dict(layer_bytes=[128 * MIB] * 12, checkpoint_host_bytes=0,
                estimated_device_bytes=4096 * MIB, schedule=dict(
                    checkpoint="adaptive", depth=12, automatic=True, manual_blocks=0))


class AllocatorTests(unittest.TestCase):
    def test_cuda_alias_is_resolved_for_fraction_without_changing_checkpoint_device(self):
        import torch

        run = NS(cfg=config(), inputs={"samples": []}, resources={})
        with (patch.object(torch.version, "hip", None),
              patch.object(torch.cuda, "current_device", return_value=2) as current,
              patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=.5, create=True) as fraction,
              patch.object(torch.cuda, "get_device_properties", return_value=NS(total_memory=16 * 1024 * MIB)) as props):
            for name, index in (("cuda", 2), ("cuda:0", 0), ("cuda:1", 1)):
                with self.subTest(device=name):
                    device = torch.device(name)
                    trial = create(run, device, NS(profile=None), {})
                    fraction.assert_called_with(torch.device("cuda", index))
                    props.assert_called_with(torch.device("cuda", index))
                    self.assertEqual(trial.allocator_limit, 8 * 1024 * MIB)
                    self.assertEqual(str(device), name)
            self.assertEqual(run.cfg["runtime"]["device"], "cuda")
            current.assert_called_once_with()

    def test_cpu_does_not_touch_cuda_and_missing_allocator_limit_is_supported(self):
        import torch

        from lp_trainer.kernels.hardware import indexed_device

        run = NS(cfg=config(), inputs={"samples": []}, resources={})
        with (patch.object(torch.version, "hip", None),
              patch.object(torch.cuda, "current_device", side_effect=AssertionError("unexpected CUDA lookup")),
              patch.object(torch.cuda, "get_per_process_memory_fraction", create=True) as fraction):
            cpu = torch.device("cpu")
            self.assertIs(indexed_device(cpu), cpu)
            self.assertIsNone(create(run, cpu, NS(profile=None), {}))
            fraction.assert_not_called()
            fraction.side_effect = [NotImplementedError(), RuntimeError(), 1.]
            for _ in range(3):
                self.assertEqual(create(run, torch.device("cuda:0"), NS(profile=None), {}).allocator_limit, 0)


class PlacementTests(unittest.TestCase):
    def test_card_preview_matches_worker_for_aligned_moss_anima_and_krea_without_mutating_plan(self):
        from lp_trainer.components import registry
        from lp_trainer.components.memory import place
        from lp_trainer.kernels.hardware import moss_query_rows

        part = dict(config=dict(dim=3072, ffn_dim=8192, num_layers=42, num_heads=24))
        for model in (*registry.MOSS_IMAGE, *registry.ANIMA, *registry.KREA2):
            with self.subTest(model=model.id):
                moss = model.architecture == "moss_image"
                depth = 42 if moss else 28
                cfg = config(adaptive_cache_policy="speed", activation_cache_mib=7850)
                cfg["components"] = dict(base_model=model.id, adapter="lora")
                cfg["training"].update(batch_size=1)
                cfg["lora"] = dict(rank=32, blocks=list(range(10, depth)))
                p = plan()
                p.update(microbatch_token_rows=4257,
                         layer_bytes=[108 * MIB + 124 * 1024] * depth,
                         estimated_device_bytes=(9790 if moss else 5400) * MIB)
                p["schedule"].update(auto_checkpoint=True, depth=depth, checkpoint_span=depth - 10)
                original = copy.deepcopy((cfg, p))
                card = dict(name="Supported", capability=(12, 0), free_mib=14913 if moss else 5510)
                free, host = card["free_mib"] * MIB, 32000 * MIB
                estimate = preview_schedule(cfg, p, card, host=host, model=model, part=part)
                self.assertEqual(original, (cfg, p))
                if moss:
                    p["attention_rows"] = moss_query_rows(p["microbatch_token_rows"], 1)
                    self.assertEqual(p["attention_rows"], 4288)
                worker = model.pipeline_placement(cfg, part, p, free, host, place(p, cfg["runtime"], free))
                self.assertIsNotNone(worker)
                self.assertEqual((estimate["planned_blocks"], estimate["planned_bytes"],
                                  estimate["prefetch_host_bytes"]), (worker.count, worker.need, worker.pinned))
                self.assertEqual(estimate["pipeline_slack_bytes"], p["schedule"]["pipeline_slack_bytes"])

    def test_price_real_cache_units_and_stop_at_the_first_tie(self):
        p = plan()
        cfg = config(adaptive_cache_policy="speed")
        before = copy.deepcopy(cfg)
        def run(capacity):
            return select(cfg, p, 4096 * MIB, 8192 * MIB, (0, 4096 * MIB), 0,
                          lambda used: min(capacity, max(0, 4096 * MIB - used - 256 * MIB)))

        self.assertEqual(run(512 * MIB).count, 8)
        self.assertEqual(p["schedule"]["pipeline_slack_bytes"], 256 * MIB)
        self.assertEqual(run(2048 * MIB).count, 12)
        self.assertIsNone(run(0))
        self.assertNotIn("pipeline_blocks", p["schedule"])
        self.assertEqual(before, cfg)

    def test_balanced_can_free_tail_only_with_enough_ram_and_no_manual_floor(self):
        def choose(host, manual=0):
            p = plan()
            choice = select(config(offload_blocks=manual), p, 4096 * MIB, host * MIB,
                            (manual, (4096 - 128 * manual) * MIB), 0,
                            lambda used: min(512 * MIB, max(0, 4096 * MIB - used - 256 * MIB)))
            self.assertEqual(p["schedule"]["pipeline_reference"], 8)
            return choice.count
        self.assertEqual(choose(8192), 12)
        self.assertEqual(choose(4200), 8)
        self.assertEqual(choose(8192, 5), 8)

    def test_preserve_full_residency_and_explicit_floor(self):
        p = plan()
        p["schedule"].update(eager_bytes=768 * MIB, eager_headroom_bytes=384 * MIB)
        for free, start, want in [(8192, 0, None), (8192, 4, 4), (4096, 0, 11)]:
            choice = select(config(offload_blocks=start, adaptive_cache_policy="speed"), p, free * MIB, 8192 * MIB,
                            (start, (4096 - 128 * start) * MIB), 0, lambda used: 0)
            self.assertEqual(choice and choice.count, want)
            if choice:
                self.assertGreaterEqual(choice.count, start)
                self.assertEqual(p["schedule"]["pipeline_floor"], start)

    def test_never_expand_when_staged_manual_incompatible_or_too_little_ram(self):
        def run(p, *, free=4096, host=8192, part=None, **opts):
            return select(config(**opts), p, free * MIB, host * MIB, (0, 4096 * MIB),
                          0, lambda used: max(0, 4096 * MIB - used), part=part)
        self.assertIsNone(run(plan(), host=2800))
        self.assertIsNone(run(plan(), free=2400))
        for change in [dict(activation_cache_mib=0), dict(device="cpu"), dict(weight_prefetch="off"),
                       dict(activation_offload=True), dict(auto_checkpoint=False), dict(auto_offload=False),
                       dict(ffn_chunk_rows=512), dict(low_vram=True), dict(adaptive_cache=False),
                       dict(adaptive_cache_policy="memory"), dict(kernel_mode="legacy")]:
            self.assertIsNone(run(plan(), **change), change)
        self.assertIsNone(run(dict(plan(), nvfp4_projections=3, nvfp4_window=False)))
        self.assertIsNone(run(dict(plan(), layer_bytes=[32 * MIB] + [128 * MIB] * 11)))
        self.assertIsNone(run(plan(), part=dict(quantization={"a": {"format": "asym_w4a8_int8"}})))
        self.assertIsNone(run(plan(), part=dict(quantization={"a": {"format": "fp8"}, "b": {"format": "int8"}})))
        mixed = dict(projection_formats={"BF16": 1, "INT8 ConvRot": 11})
        self.assertIsNone(run(plan(), part=mixed))
        self.assertIsNotNone(run(plan(), part=mixed, base_storage="int8"))
        self.assertIsNone(run(plan(), part=dict(projection_formats={"W6A8": 12})))
        with patch("lp_trainer.models.frozen_reuse.staging_preferred", return_value=True):
            self.assertIsNone(run(plan()))


class Window:
    block_bytes = 128 * MIB

    def __init__(self, wait=12, copy=85):
        self.profile = Mock()
        self.profile.summary.return_value = dict(profile_batches=4, profile_copies=64, wait_ms=wait, copy_ms=copy)
        self.resize(2, 0)

    def resize(self, depth, resident):
        self.streamed = 12 - resident
        self.slots, self.resident = range(depth), range(resident)
        return True


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.run = NS(emit=Mock())
        self.samples = [dict(bucket=(512, 512)), dict(bucket=(1024, 1024))]
        self.spec = dict(pipeline_blocks=12, pipeline_floor=4, pipeline_slack_bytes=256 * MIB)
        self.room = Reading(4096 * MIB, 6144 * MIB)
        self.window = Window()
        self.trial = PipelineTrial(self.window, self.samples, self.spec)
        self.model = NS(blocks=12)
        retention = Retention(2048 * MIB, reduced_bytes=1024 * MIB)
        retention.track(self.model, "blocks", 0, 6)
        self.control = AdaptiveCache(retention, 0, pipeline=self.trial)

    def update(self, index, seconds=.1, batch=0, remaining=100):
        self.control.observe(index, [[batch]], seconds, remaining)
        if index >= self.control.next_check:
            self.control.next_check = index + 8
            self.control._pipeline(self.run, None, index, index, self.room, False)

    def phase(self, start=1, end=8, **kwargs):
        for index in range(start, end + 1):
            self.update(index, **kwargs)

    def test_only_observed_wait_matters_and_no_eager_speed_trade(self):
        for wait in (0, 2.99):
            self.setUp()
            self.window.profile.summary.return_value.update(wait_ms=wait)
            self.phase()
            self.assertTrue(self.trial.finished)
            self.assertFalse(self.trial.changed)
            self.window.profile.summary.assert_called_once_with(wait=False)
        self.setUp()
        self.spec.update(checkpoint_eager=True, policy="speed")
        self.phase()
        self.assertFalse(self.trial.changed)
        self.assertEqual(self.model.blocks, 12)

    def test_hot_suffix_kept_on_gain_released_before_other_reductions(self):
        self.phase()
        self.assertEqual((self.window.streamed, self.model.blocks), (4, 6))
        self.phase(9, 15, seconds=.094)
        self.assertEqual(self.control.stats()["pipeline_kept"], 1)
        self.assertEqual(self.control.stats()["pipeline_pairs"], 6)
        self.control.next_check = 16
        with (patch("torch.cuda.mem_get_info", side_effect=[(32*MIB, 0), (2**31, 0)]),
              patch("torch.cuda.memory_reserved", return_value=0), patch("torch.cuda.device"),
              patch("torch.cuda.empty_cache") as release):
            self.control.poll(self.run, "cuda", 16, 16)
            release.assert_called_once()
        self.assertEqual((self.window.streamed, self.model.blocks), (12, 6))
        self.assertEqual(self.control.stats()["pipeline_kept"], 0)

    def test_pressure_at_forecast_still_reduces_if_release_was_insufficient(self):
        self.phase()
        self.control.next_check = 9
        with (patch("torch.cuda.mem_get_info", return_value=(32*MIB, 0)),
              patch("torch.cuda.memory_reserved", return_value=0), patch("torch.cuda.device"),
              patch("torch.cuda.empty_cache")):
            self.control.poll(self.run, "cuda", 9, 9)
        self.assertEqual((self.window.streamed, self.model.blocks), (12, 0))
        self.assertTrue(self.trial.finished)

    def test_reject_slow_or_unmatched_trials_and_skip_short_run(self):
        for changes in (dict(seconds=.099), dict(seconds=.05, batch=1)):
            self.setUp()
            self.phase()
            self.assertTrue(self.trial.changed)
            self.phase(9, 15, **changes)
            self.assertEqual(self.control.stats()["pipeline_kept"], 0)
            self.assertEqual((self.window.streamed, self.model.blocks), (12, 12))
        self.setUp()
        self.phase(remaining=5)
        self.assertFalse(self.trial.changed)
        self.assertTrue(self.trial.finished)

    def test_third_slot_boundaries_and_failed_allocations(self):
        self.spec.update(pipeline_slack_bytes=640*MIB)
        self.window.profile.summary.return_value.update(copy_ms=55)
        self.phase()
        self.assertEqual(self.trial.changed, Candidate(3, 0, False))
        self.phase(9, 15, seconds=.15)
        self.assertEqual(len(self.window.slots), 2)
        self.assertFalse(candidates(self.spec, 128*MIB, self.room, self.room.reserved, 512*MIB, .2, .9))
        self.setUp()
        self.window.resize = Mock(return_value=False)
        self.phase()
        self.assertTrue(self.trial.finished)
        self.assertFalse(self.trial.changed)
        self.assertEqual(self.model.blocks, 12)

    def test_unreliable_timings_and_process_limit_keep_initial_placement(self):
        for wait in (float("nan"), -1., float("inf")):
            self.setUp()
            self.window.profile.summary.return_value.update(wait_ms=wait)
            self.phase()
            self.assertTrue(self.trial.finished)
            self.assertNotIn("pipeline_wait_pct", self.trial.metrics)
            self.assertFalse(self.trial.changed)
        self.setUp()
        self.trial.allocator_limit = self.room.reserved + 64 * MIB
        self.phase()
        self.assertTrue(self.trial.finished)
        self.assertFalse(self.trial.changed)

    def test_trial_rollback_does_not_force_activations_into_newly_occupied_space(self):
        self.spec["pipeline_floor"] = 9
        self.phase()
        self.assertEqual(self.window.streamed, 9)
        self.room = Reading(512 * MIB, 6144 * MIB)
        self.phase(9, 15, seconds=.11)
        self.assertEqual(self.window.streamed, 12)
        self.assertEqual(self.model.blocks, 6)
        self.assertEqual(self.control.index, 1)
        self.assertFalse(self.trial.changed)
        self.assertEqual(self.control.next_check, 16)
        self.assertIn("显存余量恢复", self.run.emit.call_args.kwargs["message"])


class MeasurementTests(unittest.TestCase):
    def test_nonblocking_poll_waits_for_both_streams_without_synchronizing(self):
        profile = TransferProfile()
        events = [("copy", Mock(), Mock()), ("wait", Mock(), Mock())]
        profile.events = events.copy()
        profile.samples = 4
        for _, start, end in events:
            start.elapsed_time.return_value = 4.
            end.query.return_value = False
        for _, _, end in events:
            self.assertFalse(profile.summary(wait=False))
            end.query.return_value = True
        self.assertEqual(profile.summary(wait=False)["wait_ms"], 1.)
        self.assertEqual(profile.summary()["copy_ms"], 1.)
        self.assertFalse(profile.events)
        for _, _, end in events:
            end.synchronize.assert_not_called()

    def test_history_only_reorders_valid_options_and_is_device_specific(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = History(root, ["gpu-a", "test"]), History(root, ["gpu-b", "test"])
            options = [Candidate(3, 0, False), Candidate(2, 4, True)]
            a.save(options[1], True)
            self.assertFalse(b.prioritize(options))
            self.assertTrue(a.prioritize(options))
            self.assertEqual(options[0].resident, 4)
            a.save(options[0], False)
            self.assertTrue(a.prioritize(options))
            self.assertEqual(options[0].slots, 3)
            a.path.write_text("{bad", encoding="utf-8")
            self.assertFalse(a.prioritize(options))
            a.save(Candidate(2, 50, False), True)
            self.assertFalse(a.prioritize(options))
