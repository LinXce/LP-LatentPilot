"""NVFP4 encoded bits checked independently of the training decoder."""
import unittest

import torch

from lp_trainer.files import UserError
from lp_trainer.models.nvfp4_pack import diagnostic, encode, global_scale, nibbles, swizzle


class FourBitCodes(unittest.TestCase):
    def test_all_e2m1_midpoints_round_to_even_and_neighbors_are_not_ties(self):
        boundaries = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])
        low = torch.nextafter(boundaries, torch.zeros_like(boundaries))
        high = torch.nextafter(boundaries, torch.full_like(boundaries, 6.))
        x = torch.stack([low, boundaries, high])
        expected = torch.tensor([[0, 1, 2, 3, 4, 5, 6],
                                 [0, 2, 2, 4, 4, 6, 6],
                                 [1, 2, 3, 4, 5, 6, 7]], dtype=torch.uint8)
        self.assertTrue(torch.equal(nibbles(x), expected))
        self.assertTrue(torch.equal(nibbles(-x), expected + 8))

    def test_byte_order_global_peak_and_zero_groups(self):
        grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        row = torch.cat([grid, -grid, torch.zeros(16)]).view(1, -1)
        scale = global_scale([torch.zeros(32), torch.tensor([-2688.]), row], "grid")
        self.assertEqual(scale, 1.)
        codes, scales = encode(row, scale)
        self.assertEqual(codes.tolist()[0][:8], [0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef])
        self.assertTrue(torch.equal(scales.float(), torch.tensor([[1., 0.]])))
        self.assertTrue(torch.equal(diagnostic(codes, scales, scale), row))

    def test_group_scale_uses_rounded_fp8_before_encoding(self):
        x = torch.tensor([[6.35, .78] * 8 + [1.e-9] * 16])
        codes, scale = encode(x, torch.tensor(1.))
        self.assertEqual(scale.float().tolist(), [[1., 0.]])
        self.assertEqual(codes.tolist()[0], [0x72] * 8 + [0] * 8)
        self.assertEqual(diagnostic(codes, scale, torch.tensor(1.)).tolist()[0], [6., 1.] * 8 + [0.] * 16)

    def test_scale_tiles_cover_uneven_number_of_tile_columns(self):
        rows, groups = 384, 12
        logical = torch.randint(0, 127, (rows, groups), dtype=torch.uint8)
        actual = swizzle(logical)
        for row in (0, 1, 31, 32, 33, 100, 127, 128, 129, 248, 383):
            for group in range(groups):
                tile = (row // 128) * (groups // 4) + group // 4
                pos = tile * 512 + row % 32 * 16 + (row // 32) % 4 * 4 + group % 4
                self.assertEqual(actual.flatten()[pos], logical[row, group])

    def test_zero_matrix_and_unrepresentable_global_scale(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.zeros((128, 64), dtype=dtype)
            factor = global_scale([x], "zero")
            self.assertEqual(factor, 0)
            codes, scales = encode(x, factor)
            self.assertEqual(torch.count_nonzero(codes), 0)
            self.assertEqual(torch.count_nonzero(scales.float()), 0)
        for value in (float("nan"), float("inf"), torch.finfo(torch.float32).max, 1.e-45):
            with self.assertRaises(UserError):
                global_scale([torch.tensor([value])], "invalid")
