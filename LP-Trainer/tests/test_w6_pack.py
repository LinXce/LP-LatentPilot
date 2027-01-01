"""Independent verification of the CPU grouped quantizer, including boundary cells."""

import unittest

import torch

from lp_trainer.files import UserError
from lp_trainer.models.quant import unpack_w6
from lp_trainer.models.w6_pack import _group_codes, _pack, encode


class GroupedEncoder(unittest.TestCase):
    def test_neighbor_choices_attain_the_exhaustive_integer_minimum(self):
        g = torch.Generator().manual_seed(932)
        z = torch.rand(6, 16, 16, generator=g).mul_(254).sub_(127.)
        z[0] = torch.arange(-128, 128).view(16, 16).clamp_min(-127)
        z[1] = torch.arange(-128, 128).view(16, 16).mul(.5)
        z[2, 0] = 0
        z[3].mul_(.000001)
        z[4, 0] = torch.tensor([0., -.49999, -.5, -.50001, .49999, .5, .50001, 127.] * 2)
        codes, rel = _group_codes(z.flatten(1))
        decoded = unpack_w6(_pack(codes), rel).view_as(z)
        found = (decoded - z).square().sum(-1)
        raw = (z.abs().amax(-1) / 31).clamp_min(1/512).to(torch.float8_e4m3fn).view(torch.uint8)
        # Compare every signed code for each candidate scale, independent of
        # the converter's half-unit cells and the order in which ties are met.
        errors = []
        for delta in (-1, 0, 1, 2):
            trial = (raw.int() + delta).clamp_min(1).byte().view(torch.float8_e4m3fn).float()
            levels = (trial.unsqueeze(-1) * torch.arange(-32, 32)).round().clamp(-127, 127)
            e = (z.unsqueeze(-1) - levels.unsqueeze(-2)).square().amin(-1).sum(-1)
            errors.append(e)
        self.assertTrue(torch.equal(found, torch.stack(errors).amin(0)))

    def test_group_width_and_nonfinite_input(self):
        with self.assertRaisesRegex(UserError, "256 列"):
            encode(torch.zeros(2, 384), "test")
        for invalid in (float("nan"), float("inf"), float("-inf"), torch.finfo(torch.float32).max):
            with self.assertRaisesRegex(UserError, "非有限"):
                encode(torch.full((1, 256), invalid), "test")

    def test_all_codes_follow_plane_order(self):
        codes = torch.arange(64, dtype=torch.uint8).expand(7, 64)
        data = _pack(codes).view(torch.uint8)
        self.assertEqual(data[0, :4].tolist(), [16, 50, 84, 118])
        self.assertEqual(data[0, -16:].tolist(), [0]*4 + [85]*4 + [170]*4 + [255]*4)
        actual = unpack_w6(data.view(torch.int8), torch.ones(7, 4))
        self.assertTrue(torch.equal(actual, codes.float() - 32))
