"""No GPU. Compare the Windows large-file reader to native safetensors on small fixtures."""

import gc
import json
import mmap
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from lp_trainer import tensor_index
from lp_trainer.files import UserError
from lp_trainer.models import formats, weights
from lp_trainer.models.tensor_views import TensorViews
from lp_trainer.weight_tools.headers import header


class WindowsTensorViews(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "合并权重.safetensors"
        self.values = {
            "hidden": torch.arange(3 * 256 * 256).view(768, 256).bfloat16(),
            "last": torch.tensor(-.375),
            "empty": torch.zeros((2, 0, 5)),
            "half": torch.tensor([1.5], dtype=torch.float16),
            "invert": torch.arange(-128, 128, dtype=torch.int8),
            "bool": torch.tensor([False, True]),
            "E4": torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn),
            "E5": torch.arange(256, dtype=torch.uint8).view(torch.float8_e5m2),
            "comfy_quant": torch.tensor(list(b'{"format":"nvfp4"}'), dtype=torch.uint8),
        }
        save_file(self.values, self.path, metadata={"note": "权重"})
        self.enterContext(patch.object(tensor_index, "_WINDOW_THRESHOLD", 1))
        self.enterContext(patch.object(tensor_index.sys, "platform", "win32"))

    def test_metadata_and_payload_agree_with_native(self):
        with safe_open(self.path, framework="pt") as ref, weights._reader(self.path, True) as view:
            self.assertIsInstance(view, TensorViews)
            self.assertEqual(ref.keys(), view.keys())
            self.assertEqual(ref.metadata(), view.metadata())
            for key in ref.keys():
                self.assertEqual(ref.get_slice(key).get_shape(), view.get_slice(key).get_shape())
                self.assertEqual(ref.get_slice(key).get_dtype(), view.get_slice(key).get_dtype())
                a, b = ref.get_tensor(key), view.get_tensor(key)
                self.assertEqual(a.dtype, b.dtype)
                self.assertEqual(a.shape, b.shape)
                self.assertTrue(torch.equal(a.flatten().view(torch.uint8), b.flatten().view(torch.uint8)), key)
            del a, b

    def test_scanning_and_conversion_plans_never_map_payloads(self):
        with patch("safetensors.safe_open", side_effect=AssertionError), patch.object(mmap, "mmap") as mapped:
            with formats.open_header(self.path) as index:
                self.assertEqual(index.get_tensor("comfy_quant").tobytes(), b'{"format":"nvfp4"}')
                with self.assertRaises(UserError):
                    index.get_tensor("hidden")
            info = header(self.path)
            self.assertEqual(info.metadata["note"], "权重")
            self.assertEqual(info.size, self.path.stat().st_size)
            mapped.assert_not_called()

    def test_private_mapped_slice_survives_context_and_does_not_write_back(self):
        before = self.path.read_bytes()
        with weights._reader(self.path, False) as f, patch.object(mmap, "mmap", wraps=mmap.mmap) as mapped:
            q = f.get_tensor("hidden")[256:512]
            self.assertEqual(mapped.call_args.kwargs["access"], mmap.ACCESS_COPY)
        gc.collect()
        self.assertTrue(torch.equal(q, self.values["hidden"][256:512]))
        q.zero_()
        self.assertTrue(torch.equal(q, torch.zeros_like(q)))
        del q
        self.assertEqual(before, self.path.read_bytes())

    def test_network_share_without_private_views_uses_bounded_copy(self):
        with weights._reader(self.path, False) as f, patch.object(mmap, "mmap", side_effect=OSError):
            copy = f.get_tensor("hidden")
        self.assertTrue(torch.equal(copy, self.values["hidden"]))
        copy.fill_(1)
        with safe_open(self.path, framework="pt") as ref:
            self.assertTrue(torch.equal(ref.get_tensor("hidden"), self.values["hidden"]))

    def test_split_moss_qkv_and_scale_slices_survive_iteration(self):
        base = "layers.0.proj."
        key = base + "qkv.weight"
        scale = base + "qkv.scale"
        weight = (torch.arange(3 * 128 * 256) % 127).reshape(384, 256).to(torch.int8)
        save_file({key: weight, scale: torch.arange(384).float()}, self.path)
        part = dict(shards=[self.path], auxiliary=[scale],
                    quantization={key: dict(rotation=0, tensors={"scale": scale})})
        items = list(weights.tensors(part, "transformer"))
        self.assertEqual([r[0] for r in items], [base + k + ".weight" for k in "qkv"])
        for i, (_, value, _, extras) in enumerate(items):
            self.assertTrue(torch.equal(value, weight.chunk(3)[i]))
            self.assertEqual(extras["scale"][0].item(), i * 128)
        del items, value

    def test_large_index_rejects_changed_file(self):
        with self.assertRaisesRegex(UserError, "变化"):
            with formats.open_header(self.path):
                with self.path.open("ab") as stream:
                    stream.write(b"!")

    def test_corruption_is_rejected_before_exposing_any_view(self):
        a = dict(dtype="F16", shape=[2], data_offsets=[0, 4])
        b = dict(dtype="I8", shape=[4], data_offsets=[4, 8])
        bad = [
            {"a": a, "b": dict(b, data_offsets=[3, 7])}, {"a": a, "b": dict(b, data_offsets=[5, 9])},
            {"a": a}, {"a": a, "b": dict(b, shape=[5])}, {"a": a, "b": dict(b, shape=[True, 4])},
            {"a": a, "b": dict(b, shape=[-4])}, {"a": a, "b": dict(b, shape=[2**65])},
            {"a": a, "b": dict(b, dtype="UNKNOWN")}, {"a": a, "b": dict(b, data_offsets=[4, 8.0])},
            {"a": a, "b": dict(b, data_offsets=[-1, 3])}, {"a": a, "b": dict(b, shape="4")},
            {"a": a, "b": b, "__metadata__": {"k": False}}, {"a": a, "b": dict(b, dtype=[])},
            {"a": a, "b": dict(b, dtype="F4", shape=[7])}, {"a": a, "b": dict(b, shape=[1]*65+[4])},
        ]
        raw = [json.dumps(x).encode() for x in bad]
        raw += [b"[]", b'{"x":{},"x":{}}', b"{", b'{"__metadata__":[]}', b"{\xff}", b"{}"]
        with patch.object(mmap, "mmap", side_effect=AssertionError):
            for h in raw:
                self.path.write_bytes(len(h).to_bytes(8, "little") + h + bytes(8))
                with self.subTest(header=h), self.assertRaises(UserError), weights._reader(self.path, False):
                    self.fail("accepted invalid header")
            for data in (bytes(7), (100_000_001).to_bytes(8, "little"), (128).to_bytes(8, "little") + b"{}"):
                self.path.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(UserError), formats.open_header(self.path):
                    self.fail("accepted short header")

    def test_small_file_uses_native_reader_and_legacy_numpy_fallback(self):
        with patch.object(tensor_index, "_WINDOW_THRESHOLD", 2**40):
            with weights._reader(self.path, False) as file:
                self.assertNotIsInstance(file, TensorViews)
            with patch("safetensors.safe_open", side_effect=[TypeError("unexpected keyword 'backend'"), "ok"]):
                self.assertEqual(formats.open_header(self.path), "ok")
