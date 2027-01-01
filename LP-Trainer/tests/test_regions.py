import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tomli_w
import torch
from PIL import Image

from lp_trainer import config, objectives
from lp_trainer.data.batches import batch
from lp_trainer.data.report import summarize
from lp_trainer.data.samples import build_manifest, check_data, read_mask, scan
from lp_trainer.files import UserError


class Regions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for folder in ["train/sub", "mask/sub", "reg"]:
            (self.root / folder).mkdir(parents=True)
        for i, name in enumerate(["train/sub/one.jpg", "train/sub/two.jpg", "reg/prior.png"]):
            path = self.root / name
            Image.new("RGB", (128, 64), (i * 50, 10, 0)).save(path)
            path.with_suffix(".txt").write_text("person", encoding="utf8")
        self.opts = dict(directory="train", mask_directory="mask", recursive=True,
                         edits=[dict(image="sub/one.jpg", x=1.), dict(image="sub/two.jpg", exclude=True)])
        self.mask = self.root / "mask/sub/one.png"
        white = Image.new("L", (128, 64), 0)
        white.paste(255, (64, 0, 96, 64))
        white.save(self.mask)

    def load(self, **values):
        path = self.root / "regions.toml"
        path.write_text(tomli_w.dumps(dict(schema_version=1, data={"resolution": 64, "buckets": False, **values})),
                        encoding="utf8")
        return config.load(path)

    def manifest(self, cfg):
        return build_manifest(cfg, {k: {"digest": k} for k in ("text_encoder", "tokenizer", "vae")})

    def test_same_crop_flip_inversion_floor_independent_key_and_drift(self):
        cfg = self.load(**self.opts, flip=True, mask_floor=.25)
        man = self.manifest(cfg)
        base, flipped = man["samples"]
        self.assertEqual(summarize(man["samples"])["masked_items"], 2)
        check_data(cfg["data"], man)
        values = read_mask(base, stride=16)
        self.assertEqual(values[0, 0].tolist(), [1., 1., .25, .25])
        torch.testing.assert_close(read_mask(flipped, stride=16), values.flip(-1))
        other = self.manifest(self.load(**self.opts, mask_invert=True))["samples"][0]
        self.assertEqual(read_mask(other, stride=16)[0, 0].tolist(), [0., 0., 1., 1.])
        self.assertEqual(other["latents"], base["latents"])
        self.assertNotEqual(other["mask"], base["mask"])
        Image.new("L", (128, 64), 128).save(self.mask)
        with self.assertRaisesRegex(UserError, "蒙版发生变化"):
            check_data(cfg["data"], man)
        with self.assertRaisesRegex(UserError, "内容发生变化"):
            read_mask(base)
        changed = self.manifest(cfg)["samples"][0]
        self.assertEqual(changed["latents"], base["latents"])
        self.assertNotEqual(changed["mask"], base["mask"])

    def test_reject_missing_empty_bad_size_overlapping_and_conflicting(self):
        for extra in [dict(alpha_mask=True), dict(mask_directory="train/sub")]:
            with self.assertRaisesRegex(UserError, "蒙版"):
                self.load(**{**self.opts, **extra})
        for bad in [Image.new("L", (1, 1)), Image.new("L", (128, 64)), Image.new("RGBA", (128, 64))]:
            bad.save(self.mask)
            with self.assertRaisesRegex(UserError, "蒙版"):
                scan(self.load(**self.opts)["data"])
        self.mask.unlink()
        with self.assertRaisesRegex(UserError, "one.png"):
            scan(self.load(**self.opts)["data"])

    def test_mixed_batch_regions_keep_normal_images(self):
        data = self.manifest(self.load(subsets=[self.opts, dict(directory="reg", regularization="preserve",
                                                              weight=.2)]))
        class Reader:
            def tensor(_, sample, name, device):
                if name == "mask":
                    return read_mask(sample, stride=16).unsqueeze(0)
                if name == "text":
                    return torch.zeros(1, 2, 4)
                return torch.zeros(1, 3, 4, 4)
        values = batch(Reader(), data, [0, 1], "cpu", None, 0.)
        self.assertEqual(tuple(values["mask"].shape), (2, 1, 4, 4))
        self.assertEqual(values["mask"][1].min(), 1.)
        error = torch.ones_like(values["latent"])
        error[0, :, :, 2:] = 100
        loss = objectives.velocity_loss(error, torch.zeros_like(error), None, {}, values["mask"], values["weights"])
        self.assertAlmostEqual(float(loss), .6)

    def test_reg_never_selected_for_random_validation(self):
        for mode in ["class", "preserve"]:
            reg = dict(directory="reg", regularization=mode, repeats=2)
            cfg = self.load(subsets=[dict(directory="train", recursive=True), reg], validation_split=.5)
            rows = scan(cfg["data"])
            self.assertEqual(summarize(rows)["regularization_examples"], {mode: 2})
            self.assertEqual(sum(bool(s.get("validation")) for s in rows), 1)
            self.assertFalse(rows[-1].get("validation"))
            with self.assertRaisesRegex(UserError, "正则化"):
                self.load(**reg)
            with self.assertRaisesRegex(UserError, "正则化"):
                self.load(subsets=[dict(directory="train"), dict(reg, validation_only=True)])

    def test_weighted_regions_keep_per_image_gradient_for_all_losses(self):
        pred = torch.linspace(-2., 2., 24, dtype=torch.float64).reshape(2, 3, 2, 2).requires_grad_()
        mask = pred.new_tensor([[[[1., .1], [.2, 0.]]], [[[0., 0.], [0., 1.]]]])
        sigma, weights = pred.new_tensor([.2, .7]), pred.new_tensor([.65, 1.4])
        for mode in ("mse", "mae", "huber"):
            opts = dict(loss=mode, weighting="eps", huber_delta=.6)
            loss = objectives.velocity_loss(pred, torch.zeros_like(pred), sigma, opts, mask, weights)
            dist = pred.abs()
            if mode == "huber":
                dist = torch.where(dist <= .6, .5 * dist.square(), .6 * (dist - .3))
            elif mode == "mse":
                dist = dist.square()
            totals = [(dist[i] * mask[i]).sum() / (3 * mask[i].sum()) for i in range(2)]
            expected = (torch.stack(totals) * (1 - sigma).square() * weights).mean()
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(torch.autograd.grad(loss, pred)[0], torch.autograd.grad(expected, pred)[0])

    def test_frozen_teacher_handles_mixed_rows_and_restores_on_exception(self):
        class Net(torch.nn.Module):
            scale = 2.
            def forward(self, x, t, text, **kw):
                seen.append((self.scale, self.training, torch.is_grad_enabled()))
                return x * 0 + self.scale * param
        model = Net()
        seen = []
        param = torch.tensor(1., requires_grad=True)
        latent = torch.zeros(2, 1, 4, 4)
        def run():
            return objectives.flow_loss(model, latent, None, torch.Generator(), preservation=((model,), [False, True]))
        with patch.object(objectives, "flow_draw", return_value=(torch.ones_like(latent), None, torch.ones(2))):
            loss = run()
        self.assertEqual(seen, [(0., False, False), (2., True, True)])
        self.assertEqual(loss.item(), 2.5)
        loss.backward()
        self.assertEqual(param.grad.item(), 6.)
        with patch.object(model, "forward", side_effect=RuntimeError("stop")), self.assertRaises(RuntimeError):
            run()
        self.assertTrue(model.training)
        self.assertEqual(model.scale, 2.)
