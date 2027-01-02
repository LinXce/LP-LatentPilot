"""Clean-end grid, live metrics, explicit residual arithmetic, and exact resume."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import load_file

from lp_trainer import config
from lp_trainer.components.moss_image.clean_end import CleanEnd, clean_table, validate_state
from lp_trainer.components.moss_image.observation import Observation
from lp_trainer.files import UserError
from lp_trainer.models.moss import MossDiT
from lp_trainer.models.moss_residual import configure
from lp_trainer.objectives import flow_draw, timestep, velocity_loss
from tests.fixtures import DIT, tiny_pipeline


def settings(**changes):
    return dict(dict(timestep="moss", sigma_mu=-1.09, sigma_std=.95, uniform_mix=.01, sigma_cutoff=.95,
                     time_shift=1., full_noise_prob=0., moss_clean_end="progress", moss_clean_min=.12,
                     moss_clean_max=.38, moss_clean_window=8), **changes)


class CleanEndTests(unittest.TestCase):
    def test_period_is_independent_of_restart_or_final_step(self):
        clean = CleanEnd(settings(moss_clean_end="cycle"))
        for step, share in ((1, .12), (6, .25), (11, .38), (16, .25), (21, .12), (51, .38)):
            clean.begin(step, 80, steps_per_epoch=10)
            self.assertAlmostEqual(clean.share, share)
            clean.begin(step, 91, steps_per_epoch=10)
            self.assertAlmostEqual(clean.share, share)
        self.assertFalse(clean.feedback)

    def test_dataset_switch_keeps_cycle_aligned_with_actual_epochs(self):
        obs = Observation(settings(moss_clean_end="cycle", moss_residual_interval=4))
        # The first epoch stops after 3 updates. The second has 10 updates.
        obs.begin(4, 23, steps_per_epoch=10, epoch_cursor=(1, 0))
        self.assertAlmostEqual(obs.schedule.share, .38)
        self.assertTrue(obs.inspecting)
        obs.begin(9, 23, steps_per_epoch=10, epoch_cursor=(1, 5))
        self.assertAlmostEqual(obs.schedule.share, .25)
        obs.begin(14, 23, steps_per_epoch=10, epoch_cursor=(2, 0))
        self.assertAlmostEqual(obs.schedule.share, .12)
        obs = Observation(settings(moss_clean_end="progress"))
        obs.begin(4, 23, steps_per_epoch=10, epoch_cursor=(1, 0))
        previous = obs.schedule.share
        obs.begin(4, 23, steps_per_epoch=10)
        self.assertEqual(obs.schedule.share, previous)

    def test_dual_cosine_restart_uses_absolute_steps(self):
        from lp_trainer.plan import check_schedule, learning_rate

        args = dict(learning_rate=1., warmup_steps=2, schedule="dual_cosine", hold_steps=1, min_lr_ratio=0.)
        check_schedule(args, 18)
        for step, lr in ((1, .5), (2, 1.), (3, 1.), (12, .08), (13, .45), (18, .01)):
            self.assertAlmostEqual(learning_rate(args, step, 18), lr)
        with self.assertRaises(UserError):
            check_schedule(args, 4)
        with self.assertRaises(UserError):
            check_schedule({**args, "min_lr_ratio": .5}, 18)
        with self.assertRaises(UserError):
            check_schedule({**args, "warmup_steps": 11}, 18)

    def test_clean_range_and_fixed_noise_atom(self):
        self.assertAlmostEqual(clean_table(settings())[-1], .11182, places=4)
        opts = settings(full_noise_prob=.17, time_shift=1.5)
        plan = CleanEnd(opts)
        plan.begin(100, 100)
        _, _, sigma = flow_draw((8000, 1), "cpu", torch.Generator().manual_seed(19), opts, schedule=plan)
        self.assertAlmostEqual(float((sigma <= .5).float().mean()), .38, delta=.02)
        self.assertAlmostEqual(float((sigma == 1).float().mean()), .17, delta=.02)
        self.assertTrue((sigma > 0).all())
        g = torch.Generator().manual_seed(123)
        h = torch.Generator().manual_seed(123)
        self.assertEqual([timestep(g, opts) for _ in range(30)], [timestep(h, opts, schedule=None) for _ in range(30)])

    def test_feedback_is_bounded_and_needs_two_populated_windows(self):
        opts = settings(moss_clean_end="adaptive")
        plan = CleanEnd(opts)
        for lo in (2., 4.):
            self.assertEqual(plan.state["bias"], 0.)
            for _ in range(8):
                plan.observe([lo, 0., 0., 2.], [1, 0, 0, 1])
        self.assertAlmostEqual(plan.state["bias"], .025)
        validate_state(plan.state, opts)
        for malformed in (None, dict(plan.state, bias=float("nan")), dict(plan.state, updates=8),
                          dict(plan.state, previous=[]), dict(plan.state, count=[1., 1.])):
            with self.assertRaises(UserError):
                validate_state(malformed, opts)

    def test_bands_respect_masks_before_weights_and_aggregate_microbatches(self):
        observer = Observation(settings(moss_loss_by_noise=True, moss_clean_end="off"))
        observer.begin(1, 4)
        for sigmas in ([.25, .5, .75, 1.], [.11]):
            s = torch.tensor(sigmas)
            pred = torch.tensor([[[[2., 27.]]]]).expand(len(s), -1, -1, -1).requires_grad_()
            mask = torch.tensor([[[[1., 0.]]]]).expand_as(pred)
            args = pred, torch.zeros_like(pred), s, {"weighting": "eps"}, mask, s
            loss = velocity_loss(*args, observer=observer)
            ref = velocity_loss(*args)
            self.assertTrue(torch.equal(loss, ref))
            self.assertTrue(torch.equal(torch.autograd.grad(loss, pred)[0], torch.autograd.grad(ref, pred)[0]))
        stats = observer.finish()
        self.assertEqual([stats[f"moss_loss_q{i}"] for i in range(1, 5)], [4.] * 4)
        self.assertEqual([stats[f"moss_count_q{i}"] for i in range(1, 5)], [2, 1, 1, 1])

    def test_rotation_preserves_original_basis_outputs_and_input_gradients(self):
        model = MossDiT(DIT).train()
        x = torch.randn(2, 8, 3, 4, requires_grad=True)
        t = torch.tensor([88., 531.])
        ctx = torch.randn(2, 5, 32, requires_grad=True)
        params = x, ctx, model.layers[0].proj["ffn_up_gate"].weight
        dy = torch.randn_like(x)
        ref = model(x, t, ctx)
        grads = torch.autograd.grad(ref, params, dy)
        keys = set(model.state_dict())
        for fp32 in (False, True):
            configure(model, dict(moss_residual_rotation=True, moss_fp32_residual=fp32))
            out = model(x, t, ctx)
            torch.testing.assert_close(out, ref, atol=2e-5, rtol=5e-5)
            for a, b in zip(torch.autograd.grad(out, params, dy), grads, strict=True):
                torch.testing.assert_close(a, b, atol=4e-5, rtol=5e-5)
            self.assertEqual(set(model.state_dict()), keys)

    def test_bf16_projections_receive_bf16_under_fp32_residual(self):
        model = MossDiT(DIT).to(dtype=torch.bfloat16).train()
        configure(model, dict(moss_fp32_residual=True))
        x = torch.randn(2, 8, 3, 4, requires_grad=True)
        observed = []
        model.layers[0].register_forward_pre_hook(lambda m, args: observed.append(args[0].dtype))
        result = model(x, torch.ones(2), torch.randn(2, 6, 32))
        result.float().sum().backward()
        self.assertEqual(observed[0], torch.float32)
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(x.grad).all())


class CleanResume(unittest.TestCase):
    def test_offline_adapter_and_rng_match_with_partly_filled_window(self):
        self._resume("adaptive", "constant")

    def test_periodic_dual_restart_exact_resume(self):
        self._resume("cycle", "dual_cosine")

    def _resume(self, mode, curve):
        from lp_trainer.cache import encode
        from lp_trainer.core import train
        from lp_trainer.run import prepare

        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            path = tiny_pipeline(Path(d).resolve())

            def fit(resume=""):
                cfg = config.load(path)
                cfg["training"].update(moss_clean_end=mode, schedule=curve, moss_clean_window=8, moss_residual_interval=3,
                                       moss_loss_by_noise=True, max_steps=10, checkpoint_every=6)
                cfg["runtime"].update(moss_fp32_residual=True, moss_residual_rotation=True)
                cfg["resume"]["state"] = str(resume)
                run = prepare(cfg)
                events = []
                run.emit = lambda kind, **data: events.append((kind, data))
                for kind in ("latents", "text"):
                    with run.stage("cache-" + kind):
                        self.assertEqual(encode(run, kind), 0)
                with run.stage("train"):
                    train(run)
                return run.directory / "checkpoints", [r for k, r in events if k == "progress"]

            full, event = fit()
            tail, resumed = fit(full / "step_00000006")
            self.assertEqual([e["step"] for e in event if "moss_residual_layer" in e], [1, 3, 6, 9, 10])
            for a, b in zip(event[6:], resumed, strict=True):
                self.assertEqual({k: v for k, v in a.items() if k.startswith("moss_")},
                                 {k: v for k, v in b.items() if k.startswith("moss_")})
            for name in ("trainable.safetensors", "rng/streams.safetensors", "optimizer/muon.safetensors"):
                one, two = [load_file(p / "step_00000010" / name) for p in (full, tail)]
                self.assertEqual(one.keys(), two.keys())
                for key in one:
                    self.assertTrue(torch.equal(one[key], two[key]), key)
