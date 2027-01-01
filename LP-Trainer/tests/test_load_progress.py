"""Exercise model loading and the cooperative stopped path without taking a step."""

import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from lp_service.events import parse
from lp_trainer import core
from lp_trainer.models import load_progress as progress
from lp_trainer.models.frozen_reuse import Slot, queued
from lp_trainer.models.weights import assign


class Loading(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.part = {"projection_formats": {"BF16": 3}}
        self.run = SimpleNamespace(
            cfg={"runtime": {"compute_mode": "deterministic"}, "components": {"base_model": "moss_image_base"},
                 "training": {"gradient_accumulation_steps": 1, "seed": 13}, "sample": {}},
            inputs={"samples": []}, parts={"transformer": self.part},
            stopping=Mock(return_value=False),
            emit=lambda name, **kw: self.events.append((name, kw)),
        )
        self.items = [("q",), ("norm",), ("k",), ("v",)]
        self.select = lambda k: k != "norm"

    def test_loading_emits_sparse_structured_progress_and_skips_other_components(self):
        with progress.building(self.run):
            self.assertIs(progress.track(self.items, self.part, "text_encoder", self.select), self.items)
            self.assertIs(progress.track(self.items, self.part.copy(), "transformer", self.select), self.items)
            with patch.object(progress, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, .1, .3, 2.1, 2.2]))):
                rows = list(progress.track(self.items, self.part, "transformer", self.select))
        self.assertIsNone(progress.current())
        self.assertEqual(rows, self.items)
        self.assertEqual(self.events, [("model_loading", dict(completed=i, total=3)) for i in (0, 2, 3)])
        self.assertEqual(self.run.stopping.call_count, 4)

    def test_no_fictitious_final_progress_on_stop_or_io_failure(self):
        def failing():
            yield self.items[0]
            raise OSError("disk")
        with progress.building(self.run):
            with self.assertRaises(OSError):
                list(progress.track(failing(), self.part, "transformer", self.select))
        self.assertEqual(len(self.events), 1)
        self.run.stopping.return_value = True
        with progress.building(self.run), self.assertRaises(progress.LoadStopped):
            list(progress.track(self.items, self.part, "transformer", self.select))
        self.assertEqual(len(self.events), 1)

    def test_stop_during_assignment_does_not_cache_or_mark_started(self):
        slot = Slot()
        seen = []
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        def source():
            for i in range(3):
                seen.append(i)
                yield f"{i}.weight", torch.ones(128, 128), 0, {}
        def build(*args, **kwargs):
            module = torch.nn.Sequential(*(torch.nn.Linear(128, 128, False, device="meta") for _ in range(3)))
            return assign(module, self.part, "transformer", storage="nvfp4", items=source(),
                          quantize_if=lambda _: True)
        self.run.selection = SimpleNamespace(build=build)
        self.run.stopping.side_effect = [False, False, True]
        with queued(slot, True), patch.object(core, "training_plan", return_value=SimpleNamespace(total_steps=10)), \
                patch.object(core, "select_device", return_value=torch.device("cpu")), \
                patch.object(core, "make_optimizer", side_effect=AssertionError), \
                patch.object(core, "write_json", side_effect=AssertionError), \
                patch.object(progress, "time", SimpleNamespace(monotonic=Mock(side_effect=[0., 1.]))):
            code = core._train(self.run, SimpleNamespace(max_training_tokens=None), None, 0.)
        self.assertEqual(code, 130)
        self.assertEqual(seen, [0])
        self.assertIsNone(progress.current())
        self.assertEqual(slot.size, 0)
        self.assertEqual(self.events[-1], ("stopped", dict(stage="train", saved=False)))

    def test_only_valid_loading_events_during_train(self):
        def item(done, total, stage="train"):
            data = dict(v=1, run_id="abc", event="model_loading", completed=done, total=total)
            return parse(b"[LP_EVENT] " + json.dumps(data).encode(), "abc", stage, {})
        self.assertEqual(item(0, 3)[0], "model_loading")
        self.assertIsNone(item(1, 3, "cache-text"))
        for bad in ((-1, 3), (True, 2), (0, 0), (4, 3), ("1", 2), (1, 3.5)):
            self.assertIsNone(item(*bad))
