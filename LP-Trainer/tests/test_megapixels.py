"""Pixel limits are native training inputs, not a rounded square in a client."""
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from lp_trainer import config
from lp_trainer.components.registry import REGISTRY
from lp_trainer.data.samples import bucket, scan
from lp_trainer.data.size import pixel_bucket, pixel_limit
from lp_trainer.files import UserError
from lp_trainer.identity import settings_digest


class PixelLimitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def settings(self, **kwargs):
        data = dict(directory=".", caption_format="fixed", fixed_caption="image", **kwargs)
        return config.parse(dict(schema_version=1, data=data), self.root, data_only=True)

    def test_default_and_integer_mp_schema_all_components(self):
        for base, adapter in REGISTRY.matrix:
            with self.subTest(base=base, adapter=adapter):
                schema = config.schema(base, adapter)
                self.assertIn(["data.resolution", "data.megapixels", "data.resolutions"], schema["exclusive"])
                fields = schema["fields"]
                mp = fields["data.megapixels"]
                side = fields["data.resolution"]
                for k in ("minimum", "maximum", "default"):
                    self.assertEqual(mp[k], side[k] ** 2 / 1_000_000)
                self.assertIsNone(mp["multiple_of"])
                cfg = config.parse(dict(schema_version=1, data=dict(directory=".", megapixels=1)),
                                   self.root, data_only=True, base_model=base, adapter=adapter)
                self.assertNotIn("resolution", cfg["data"])
                self.assertEqual(pixel_limit(cfg["data"]), 1_000_000)
        default = self.settings()
        explicit = self.settings(resolution=1024)
        self.assertEqual(default, explicit)
        self.assertNotIn("megapixels", explicit["data"])
        equal = self.settings(megapixels=1.048576)
        self.assertEqual(settings_digest(default), settings_digest(equal))
        self.assertEqual(equal["data"]["megapixels"], 1.048576)
        self.assertNotEqual(settings_digest(default), settings_digest(self.settings(megapixels=1)))
        self.assertNotEqual(settings_digest(self.settings(resolution=992)),
                            settings_digest(self.settings(megapixels=1)))

    def test_invalid_or_ambiguous_sizes(self):
        for value in (0, -1, 0.004095, 4.194305, "1", True, [], None, math.nan, math.inf, 0.1000001):
            with self.subTest(value=value), self.assertRaisesRegex(UserError, "data.megapixels"):
                self.settings(megapixels=value)
        for value in (0.004096, 0.123456, 1, 1.000001, 4.194304):
            self.assertEqual(pixel_limit(self.settings(megapixels=value)["data"]), round(value * 1e6))
        with self.assertRaisesRegex(UserError, "只能设置一个"):
            self.settings(megapixels=1.048576, resolution=1024)
        with self.assertRaisesRegex(UserError, "倍数"):
            self.settings(resolution=1000)

    def test_real_images_use_the_full_budget_and_never_upscale(self):
        for name, wh in (("landscape", (2000, 1000)), ("portrait", (1000, 2000)),
                         ("small", (163, 97)), ("square", (1200, 1200))):
            Image.new("RGB", wh, "orange").save(self.root / (name + ".png"))

        def shapes(**settings):
            return {Path(row["image"]).stem: row["bucket"]
                    for row in scan(self.settings(**settings)["data"], stride=16)}

        self.assertEqual(shapes(megapixels=1, buckets=True),
                         dict(landscape=[1408, 704], portrait=[704, 1408],
                              small=[160, 96], square=[992, 992]))
        self.assertEqual(shapes(resolution=992, buckets=True)["landscape"], [1392, 688])
        self.assertEqual(shapes(megapixels=1.048576), shapes(resolution=1024))
        self.assertEqual(shapes(megapixels=1, buckets=False),
                         dict(landscape=[992, 992], portrait=[992, 992],
                              small=[96, 96], square=[992, 992]))
        self.assertEqual(shapes(megapixels=0.524288, buckets=True)["landscape"], [1024, 512])

    def test_one_mp_preserves_exact_stride_boundaries(self):
        # 3388 * (1000 / sqrt(3388 * 4375)) is 879.9999999999999 in binary64.
        # An intermediate float truncation would lose a full 16-pixel stride.
        for w, h, area, expected in ((3388, 4375, 1_000_000, (880, 1136)),
                                     (1552, 2425, 250_000, (400, 624))):
            self.assertEqual(pixel_bucket(w, h, pixels=area, buckets=True, stride=16), expected)
            self.assertEqual(pixel_bucket(h, w, pixels=area, buckets=True, stride=16), expected[::-1])
        self.assertEqual(bucket(2000, 1000, 992, True, stride=16), (1392, 688))

    def test_non_square_boundary_and_component_alignment(self):
        for stride in (8, 16, 32):
            for a, b in ((2048, 1024), (1024, 2048), (2048, 2048), (123, 345), (64, 64)):
                for limit in (4096, 524287, 524288, 524289, 999999, 1000000, 1048576, 4194304):
                    w, h = pixel_bucket(a, b, pixels=limit, buckets=True, stride=stride)
                    self.assertEqual((w % stride, h % stride), (0, 0))
                    self.assertLessEqual(w * h, limit)
                    self.assertTrue(stride <= w <= a and stride <= h <= b)
        for value, size in ((524287, (1008, 496)), (524288, (1024, 512))):
            self.assertEqual(pixel_bucket(2048, 1024, pixels=value, buckets=True, stride=16), size)
        with self.assertRaisesRegex(UserError, "宽高比"):
            pixel_bucket(4096, 16, pixels=65536, buckets=True, stride=16)
