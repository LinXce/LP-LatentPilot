"""Frozen text replay is optional and local to the encoder being used."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from lp_trainer.models import text_graph as graph

RUNTIME = dict(device="cuda", compute_mode="fast_bf16", kernel_mode="auto")


class Policy(unittest.TestCase):
    def test_only_likely_reuse_and_preserve_explicit_settings(self):
        def pick(count=16, length=50, **options):
            tokens = {i: torch.empty(1, length) for i in range(count)}
            return graph.candidate(tokens, {**RUNTIME, **options})

        self.assertIsNone(pick(15))
        self.assertEqual((50, 16), pick())
        self.assertIsNone(pick(23, 130))
        self.assertEqual((130, 24), pick(24, 130))
        self.assertIsNone(pick(64, 193))
        self.assertIsNone(pick(30, 1))
        for args in ({"low_vram": True}, {"device": "cpu"}, {"kernel_mode": "legacy"},
                     {"text_encoder_batch_size": 2}, {"compute_mode": "deterministic"},
                     {"adaptive_cache_policy": "memory"}):
            self.assertIsNone(pick(**args))
        self.assertIsNone(graph.candidate({i: torch.empty(1, 10 + i % 5) for i in range(40)}, RUNTIME))

    def test_count_capture_and_both_check_passes(self):
        self.assertTrue(graph.faster([64, 65], [39, 40], 90, 20))
        self.assertFalse(graph.faster([64, 65], [39, 40], 90, 5))
        self.assertFalse(graph.faster([64, 100], [39, 65], 10, 100))
        self.assertFalse(graph.faster([64, 100], [39, 62], 10, 100))

    def test_paged_or_tight_budget_does_not_create_a_graph(self):
        model = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"), training=False,
                                layers=torch.nn.Linear(1, 1))
        with (patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
              patch.object(graph, "device_space", return_value=(0, 512 * 2**20)) as space,
              patch.object(graph, "Replay") as make):
            self.assertIsNone(graph.prepare(model, (24, 40), torch.device("cuda"), RUNTIME, self.fail))
            space.assert_not_called()
            model.layers = torch.nn.Identity()
            self.assertIsNone(graph.prepare(model, (24, 40), torch.device("cuda"), RUNTIME, self.fail))
            make.assert_not_called()


@unittest.skipUnless(os.environ.get("LP_TEST_CUDA") == "1" and torch.cuda.is_available(), "CUDA required")
class Replay(unittest.TestCase):
    @torch.inference_mode()
    def run_case(self, fail):
        events = []

        def model(inputs_embeds, **kw):
            result = inputs_embeds.square()
            masks = kw.get("attention_mask")
            if masks is not None:
                self.assertEqual(masks, dict(full_attention=None, linear_attention=None))
                if fail == "capture":
                    raise ValueError("unsupported version")
            shift = 1 if masks is not None and fail == "mismatch" else 0
            return SimpleNamespace(last_hidden_state=result + shift)

        dev = torch.device("cuda", 0)
        active = graph.Replay(model, (24, 16), dev, lambda _, **kw: events.append(kw))
        with patch.object(graph, "faster", return_value=fail != "slow"):
            for i in range(16):
                x = torch.full((1, 24, 128), i, device=dev, dtype=torch.bfloat16)
                out = active.forward(x)
                if out is not None:
                    self.assertTrue(torch.equal(out, x.square()))
                else:
                    self.assertTrue(active.disabled)
                self.assertIsNone(active.forward(x[:, :12]))
        self.assertEqual(1, len(events))
        self.assertEqual(not fail, events[0]["enabled"])
        self.assertEqual(0 if fail else 12, active.uses)
        self.assertIsNone(active.graph)
        self.assertIsNone(active.src)
        self.assertIsNone(active.dst)

    def test_changes_inputs_and_releases_graph(self):
        self.run_case(None)

    def test_capture_mismatch_and_insufficient_speed_all_keep_the_reference(self):
        for fail in ("capture", "mismatch", "slow"):
            with self.subTest(fail=fail):
                self.run_case(fail)
