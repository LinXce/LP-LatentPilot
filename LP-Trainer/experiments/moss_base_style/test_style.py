"""Focused tests for the opt-in MOSS experiment. No real model or device needed."""
from collections import Counter
from pathlib import Path
import random
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
import torch
from torch.nn import functional as F

from design import EXTRA_DETAIL, REFERENCE_FRACTION
from objective import Session, components, local_objective
from schedule import CUTS, audit, band, redistribute, short_slots, state_id


class Allocation(unittest.TestCase):
    def test_real_boundaries_and_uneven_epochs(self):
        self.assertEqual([band(t) for t in CUTS], list(range(len(CUTS))))
        self.assertEqual([band(t+1) for t in CUTS[:-1]], list(range(1, len(CUTS))))
        for n, epochs in [(1,1),(2,15),(9,3),(44,50),(52,50)]:
            rng = random.Random(9142)
            order = [i for _ in range(epochs) for i in rng.sample(range(n), n)]
            ts = rng.choices([1, 199, 200, 201, 400, 555, 600, 740, 950, 999, 1000], k=len(order))
            indices = redistribute(order, ts, n, 41)
            self.assertEqual(indices, redistribute(order, ts, n, 41))
            rows = [dict(image=o, a=t, b=ts[j], source=j+1) for o,t,j in zip(order,ts,indices)]
            self.assertLessEqual(audit(rows,n)["max_prefix_gap"], 1)
            for start in range(0,len(rows),n):
                part = rows[start:start+n]
                self.assertEqual(Counter(r["a"] for r in part), Counter(r["b"] for r in part))
            self.assertEqual(sorted(redistribute(order, [200]*len(ts), n, 2)),list(range(len(ts))))

    def test_short_text_balance(self):
        ids = list(range(44))*50
        ts = random.Random(8).choices(CUTS, k=len(ids))
        short = short_slots(ids, ts, 88)
        counts = Counter((ids[i],ts[i]) for i in short)
        self.assertEqual(Counter(ids[i] for i in short), {i:25 for i in set(ids)})
        for k,count in Counter(zip(ids,ts)).items():
            self.assertLessEqual(abs(count-2*counts[k]), 1)

    def test_broken_input_is_rejected(self):
        for args in [([1,2],[200,1001],2), ([1,1],[200,300],2), ([1,2],[100],2),
                     ([1,2,2,2],[10]*4,2)]:
            with self.assertRaises(ValueError):
                redistribute(*args, 0)
        with self.assertRaises(ValueError):
            audit([dict(image=1,a=840,b=400,source=1)],1)


class Isolation(unittest.TestCase):
    def test_explicit_cuda_index_and_restore(self):
        from worker import core, indexed_device
        real = core.select_device
        with patch.object(core, "select_device", return_value=torch.device("cuda")) as stub:
            with patch.object(torch.cuda, "current_device", return_value=2):
                with self.assertRaises(InterruptedError), indexed_device():
                    self.assertEqual(core.select_device({}), torch.device("cuda:2"))
                    raise InterruptedError
                self.assertIs(core.select_device, stub)
        self.assertIs(core.select_device, real)

    def test_native_mse_and_noise_equal_for_identical_draw(self):
        from lp_trainer.components.flow import FlowSession
        from lp_trainer.objectives import flow_draw

        cfg = {"data": {"caption_dropout": 0.}, "training": {"loss": "mse", "weighting": "none"}}
        layer = torch.nn.Parameter(torch.tensor(.5))
        native = FlowSession()
        native.device = torch.device("cpu")
        native.run = SimpleNamespace(cfg=cfg, inputs={"samples": [{"weight":1.}]})
        native.model = lambda x,t,context,context_mask: x*layer
        reader = SimpleNamespace(tensor=lambda sample, kind, dev: torch.ones(
            (1,8,6,5) if kind=="latents" else (1,3,12)))
        rng = torch.Generator().manual_seed(0)
        _, times, _ = flow_draw((1,8,6,5), native.device, rng, cfg["training"])
        row = dict(image=1, step=1, a=int(times.item()), b=int(times.item()), rng_after=state_id(rng))
        losses, grads = [], []
        for arm in ("A","B"):
            val = Session(native, arm, [row]).loss(reader, [0], torch.Generator().manual_seed(0))
            losses.append(val.item())
            grads.append(torch.autograd.grad(val, layer)[0].item())
        self.assertEqual(losses[0],losses[1])
        self.assertEqual(grads[0],grads[1])
        with self.assertRaises(ValueError):
            Session(native,"B",[row]).loss(reader,[0],torch.Generator().manual_seed(1))
        with self.assertRaises(ValueError):
            Session(native,"B",[row]).loss(reader,[1],torch.Generator().manual_seed(0))


class Diagnostics(unittest.TestCase):
    def test_image_is_the_unit_and_gains_are_control_minus_trial(self):
        from diagnostics import paired_images
        d = dict(probe_seed=7, probe_times=[600,875,990], held_out=[2,4])
        report = dict(experiment=d, train_ids=[1], weights={"A":{}, "B":{}},
                      paired=[dict(trial="B",control="A")])
        cases = []
        for arm in ("base","A","B"):
            for image in (1,2,4):
                for ts in d["probe_times"]:
                    value = 1. if arm!="B" else (.5 if image==2 else 1.25)
                    cases.append(dict(arm=arm, image=image, ts=ts, seed=7+997*(image-1),
                                      role="train" if image==1 else "holdout",
                                      mse=value, detail=value, regional=0., **{"global":0.}))
        _, summary = paired_images(cases,report)
        r = summary[0]
        self.assertEqual((r["images"],r["wins"]), (2,1))
        self.assertEqual(r["gain"],.125)
        self.assertEqual((r["drop_one_min"],r["drop_one_max"]),(-.25,.5))
        for failed in (cases[1:], cases + [cases[0]], [dict(cases[0],seed=0)]+cases[1:]):
            with self.assertRaises(ValueError):
                paired_images(failed,report)

    def test_variability_recovery_on_known_signal(self):
        from diagnostics import describe
        rng = random.Random(10)
        steps = []
        for epoch in range(1,21):
            for image in rng.sample(range(1,9),8):
                t = rng.randrange(1,1001)
                steps.append(dict(step=len(steps)+1,epoch=epoch,image=image,ts=t,
                                  norm=rng.random(),mse=image/10+t/2000))
        scores = describe(steps,"A",8)
        self.assertAlmostEqual(scores["r2_image_sigma"],1)
        self.assertLess(scores["r2_image"],.99)
        self.assertLess(scores["r2_sigma"],.99)
        self.assertIsNone(describe(steps[:16],"A",8)["r2_image_sigma"])
        with self.assertRaises(ValueError):
            describe(steps[:-1],"A",8)

    def test_transient_cuda_release_and_busy_guard(self):
        from experiment import gpu_available
        with patch("experiment.time.sleep"), patch("experiment.subprocess.check_output") as query:
            query.side_effect = ["14500, 99", "11000, 0", "14000, 0"]
            gpu_available(13000)
            self.assertEqual(query.call_count,3)
            query.side_effect = None
            query.return_value = "14000, 78"
            with self.assertRaises(ValueError):
                gpu_available(13000)


class SpatialObjective(unittest.TestCase):
    def test_partial_tiles_and_gradients(self):
        for h,w in [(1,1),(3,8),(17,9),(48,85)]:
            x = torch.randn(1,2,h,w,dtype=torch.float64,requires_grad=True)
            parts = components(x)
            self.assertAlmostEqual(sum(parts).item(), x.square().mean().item(), places=10)
            tiled = F.avg_pool2d(x,4,stride=4,ceil_mode=True,count_include_pad=False)
            projected = tiled.repeat_interleave(4,-2).repeat_interleave(4,-1)[...,:h,:w]
            ref = (x.square().mean()+EXTRA_DETAIL*(x-projected).square().mean())/(1+EXTRA_DETAIL*REFERENCE_FRACTION)
            value, raw = local_objective(x,875)
            torch.testing.assert_close(raw, x.square().mean())
            torch.testing.assert_close(value,ref)
            torch.testing.assert_close(torch.autograd.grad(value,x)[0],torch.autograd.grad(ref,x)[0])

    def test_gates_and_constant_error(self):
        x = torch.ones(1,2,5,5)
        for t in (1,600,876,1000):
            obj,base = local_objective(x,t)
            self.assertIs(obj,base)
        self.assertLess(local_objective(x,601)[0].item(),1.)
        self.assertEqual(components(x)[2].item(),0.)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
