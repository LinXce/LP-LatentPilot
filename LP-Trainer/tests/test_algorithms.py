import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from lp_trainer import checkpoint, config
from lp_trainer.cache import encode
from lp_trainer.core import train
from lp_trainer.files import UserError
from lp_trainer.methods.lora import inject, parameters
from lp_trainer.models.moss import MossDiT
from lp_trainer.objectives import flow_loss, timestep
from lp_trainer.optimization import Average, Lion
from lp_trainer.plan import epoch_batches, learning_rate, training_plan
from lp_trainer.run import prepare
from tests.fixtures import DIT, tiny_pipeline


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(14)
        torch.set_num_threads(1)

    def test_mixed_caption_batch_matches_individual_gradients(self):
        model = MossDiT(DIT)
        params = parameters(inject(model, 4, 8))
        for key, p in params.items():
            if key.endswith(".up"):
                torch.nn.init.normal_(p, std=0.01)
        latent = torch.randn(2, 8, 4, 5)
        ctx = torch.randn(2, 7, 32)
        t = torch.tensor([543., 920.])
        lengths = (3, 7)
        mask = torch.arange(7) < torch.tensor(lengths)[:, None]
        actual = model(latent, t, ctx, context_mask=mask)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        gradients = [p.grad.clone() for p in params.values()]
        model.zero_grad(set_to_none=True)
        single = torch.cat([model(latent[i:i+1], t[i:i+1], ctx[i:i+1, :length])
                            for i, length in enumerate(lengths)])
        single.backward(grad)
        torch.testing.assert_close(actual, single, atol=1e-5, rtol=1e-5)
        for p, expected in zip(params.values(), gradients, strict=True):
            torch.testing.assert_close(p.grad, expected, atol=1e-5, rtol=1e-4)

    def test_lora_selection_and_dropout_recompute(self):
        model = MossDiT(DIT)
        params = parameters(inject(model, 4, 4, targets="qv", blocks=[1], dropout=.3))
        self.assertEqual(set(params), {f"layers.1.proj.{key}.{side}"
                                      for key in "qv" for side in ("down", "up")})
        latent = torch.randn(1, 8, 4, 4)
        ctx = torch.randn(1, 4, 32)
        results = []
        for enabled in (True, False):
            model.zero_grad(set_to_none=True)
            model.gradient_checkpointing = enabled
            torch.manual_seed(567)
            model(latent, torch.tensor([50]), ctx).sum().backward()
            results.append([p.grad.clone() for p in params.values()])
        for a, b in zip(*results, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_ratio_warmup_uses_optimizer_updates(self):
        args = dict(batch_size=1, gradient_accumulation_steps=1, max_epochs=50, warmup_ratio=.05,
                    warmup_steps=0, schedule="constant", learning_rate=5e-5)
        for count, epochs, expected in [(76, 50, 190), (90, 50, 225), (70, 40, 140), (3, 1, 1)]:
            with self.subTest(count=count):
                samples = [{"bucket": [64, 64], "repeats": count}]
                plan = training_plan(dict(args, max_epochs=epochs), samples)
                self.assertEqual(plan.total_steps, epochs * count)
                self.assertEqual(plan.warmup_steps, expected)
                self.assertAlmostEqual(learning_rate(args, 1, plan.total_steps), 5e-5 / expected)
                for step in (expected, plan.total_steps):
                    self.assertAlmostEqual(learning_rate(args, step, plan.total_steps), 5e-5)
        plan = training_plan(dict(args, gradient_accumulation_steps=2, batch_size=2),
                             [{"bucket": [64, 64], "repeats": 9}])
        self.assertEqual((plan.steps_per_epoch, plan.total_steps, plan.warmup_steps), (3, 150, 7))
        plan = training_plan(dict(args, max_epochs=0, max_steps=11, warmup_ratio=1.), samples)
        self.assertEqual((plan.total_steps, plan.warmup_steps), (11, 11))

    def test_buckets_repeated_tail_and_schedule(self):
        samples = [{"bucket": [64, 80], "repeats": 3},
                   {"bucket": [64, 64], "repeats": 2},
                   {"bucket": [64, 80], "repeats": 2}]
        args = dict(batch_size=2, gradient_accumulation_steps=3, max_epochs=4,
                    warmup_steps=2, schedule="linear", min_lr_ratio=.2, learning_rate=1.)
        plan = training_plan(args, samples)
        self.assertEqual((plan.examples, plan.batches, plan.steps_per_epoch, plan.total_steps),
                         (7, 4, 2, 8))
        batches = epoch_batches(samples, 2, 67, 0)
        self.assertEqual(batches, epoch_batches(samples, 2, 67, 0))
        self.assertEqual(sorted(i for group in batches for i in group), [0, 0, 0, 1, 1, 2, 2])
        self.assertTrue(all(len({tuple(samples[i]["bucket"]) for i in b}) == 1 for b in batches))
        self.assertEqual([learning_rate(args, i, 8) for i in (1, 2, 8)], [.5, 1., .2])
        for method in ("cosine", "linear"):
            values = [learning_rate(dict(args, schedule=method), i, 8) for i in range(2, 9)]
            self.assertTrue(all(y < x for x, y in zip(values[:-1], values[1:], strict=True)))

    def test_masked_losses_and_endpoints(self):
        class Zero:
            def __call__(self, x, *args, **kwargs):
                return torch.zeros_like(x)

        latent = torch.tensor([[[[2., 100.]]]])
        mask = torch.tensor([[[[1., 0.]]]])
        generator = torch.Generator().manual_seed(42)
        self.assertEqual(timestep(generator, {"full_noise_prob": 1.}), 1000)
        for mode in ("moss", "uniform", "logit_normal"):
            self.assertTrue(all(1 <= timestep(generator, {"timestep": mode}) <= 1000
                                for _ in range(100)))
        with patch("lp_trainer.objectives.timestep", return_value=250), \
                patch("lp_trainer.objectives.torch.randn", return_value=torch.zeros_like(latent)):
            for loss, expected in (("mse", 4), ("mae", 2), ("huber", 1.5)):
                for weighting, factor in (("none", 1), ("x0", .25**2), ("eps", .75**2)):
                    result = flow_loss(Zero(), latent, None, generator, mask=mask,
                                       settings=dict(loss=loss, weighting=weighting, huber_delta=1.),
                                       weights=torch.tensor([2.]))
                    self.assertAlmostEqual(result.item(), expected * factor * 2)

    def test_lion_and_ema_restoration_after_error(self):
        p = torch.nn.Parameter(torch.tensor([1., -1.]))
        opt = Lion([p], .1, .1)
        p.grad = torch.tensor([.5, -.5])
        opt.step()
        torch.testing.assert_close(p, torch.tensor([.89, -.89]))
        torch.testing.assert_close(opt.state[p]["exp_avg"], torch.tensor([.005, -.005]))
        ema = Average(dict(ema_window=1., ema_device="cpu"), 2, torch.device("cpu"))
        ema.update({"a": p})
        p.detach().fill_(0)
        ema.update({"a": p})
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with ema.for_sampling({"a": p}, True):
                torch.testing.assert_close(p, torch.tensor([.445, -.445]))
                raise RuntimeError("cancel")
        torch.testing.assert_close(p, torch.zeros(2))

    def test_lion_cosine_ema_exact_resume_with_variable_batches(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            path = tiny_pipeline(root)
            Image.new("RGBA", (64, 64), (120, 60, 0, 190)).save(root / "data/0.png")
            config_text = """schema_version=1
[model]
root="model"
offline=true
[data]
directory="data"
resolution=64
buckets=false
repeats=3
[lora]
targets="qv"
blocks=[0, 1]
rank=4
dropout=0.1
[training]
precision="fp32"
optimizer="lion"
schedule="cosine"
warmup_steps=1
min_lr_ratio=0.2
max_epochs=2
ema_window=0.6
save_every=2
save_every_epochs=1
batch_size=2
gradient_accumulation_steps=2
loss="huber"
[runtime]
device="cpu"
base_storage="int8"
offload_blocks=1
[sample]
prompts=["forest"]
negative_prompt="fog"
steps=2
width=64
height=64
skip_layer=0
use_ema=true
"""
            path.write_text(config_text, encoding="utf8")

            def launch():
                run = prepare(config.load(path))
                for kind in ("latents", "text"):
                    with run.stage("cache-" + kind):
                        encode(run, kind)
                with run.stage("train"):
                    self.assertEqual(train(run), 0)
                return run

            first = launch()
            mid = first.directory / "checkpoints/step_00000002"
            info = checkpoint.inspect_state(mid)
            self.assertEqual((info["epoch"], info["offset"]), (0, 4))
            self.assertTrue(info["ema"])
            rerun = config_text.replace("offline=true", "offline=false").replace(
                'prompts=["forest"]', 'prompts=["riverside"]\nevery_steps=1').replace(
                'save_every=2', 'save_every=0').replace('[runtime]', '[runtime]\ncache_dir="shared"')
            path.write_text(rerun + f'[resume]\nstate="{mid.as_posix()}"\n')
            second = launch()
            for name in ("trainable.safetensors", "optimizer/lion.safetensors",
                         "ema.safetensors", "rng/streams.safetensors"):
                a, b = [load_file(r.directory / "checkpoints/step_00000006" / name)
                        for r in (first, second)]
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    self.assertTrue(torch.equal(a[k], b[k]), k)
            for name in ("lora.safetensors", "lora-ema.safetensors"):
                self.assertTrue((second.directory / "exports" / name).exists())
            (mid / "ema.safetensors").write_bytes(b"bad")
            with self.assertRaisesRegex(UserError, "损坏"):
                checkpoint.inspect_state(mid)
