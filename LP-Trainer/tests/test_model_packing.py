"""Exercise the frozen-weight copy writer against the actual training reader."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError, sha256
from lp_trainer.models import packing, packing_writer
from lp_trainer.models.quant import compress, rotate_groups
from lp_trainer.models.weights import assign
from tests.test_projection_precision import tiny_module, tiny_moss


class Packing(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.model = REGISTRY.models["moss_image_base"]

    def make(self, width=8, bad=False):
        cfg = self.directory / "config.json"
        cfg.write_text(json.dumps(dict(_class_name="MOSSImageTransformer", latent_channels=4,
                                       text_dim=width, num_layers=1, ffn_dim=2 * width, dim=width)))
        src = [self.directory / f"part-{i}.safetensors" for i in range(2)]
        g = torch.Generator().manual_seed(38)
        def data(rows, cols, dtype=torch.bfloat16):
            return torch.randn((rows, cols), generator=g, dtype=dtype)
        weights = {
            "video_embedder.weight": data(width, 4),
            "text_embedder.proj.weight": data(width, width, torch.float32),
            "layers.0.proj.qkv.weight": data(3 * width, width, torch.float16),
            "layers.0.proj.o.weight": data(width, width),
            "layers.0.proj.ffn_down.weight": data(width, 2 * width, torch.float32),
            "layers.0.proj.ffn_up_gate.weight": data(4 * width, width),
        }
        weights["layers.0.proj.o.weight"][0].zero_()
        if bad:
            weights["layers.0.proj.qkv.weight"][1, 0] = float("nan")
        for idx, shard in enumerate(src):
            save_file({k: v for j, (k, v) in enumerate(weights.items()) if j % 2 == idx}, shard)
        return [cfg, *src], weights

    def test_text_copy_skips_vision_and_head_preserves_gates_and_rejects_bias(self):
        cfg = self.directory / "config.json"
        cfg.write_text(json.dumps(dict(model_type="qwen3_5_text", hidden_size=256, vocab_size=16)))
        src = self.directory / "text.safetensors"
        target = "model.language_model.layers.0.linear_attn."
        gate = target+"in_proj_b.weight"
        key = target+"out_proj.weight"
        data = {"model.language_model.embed_tokens.weight": torch.zeros(16,256),
                "model.language_model.norm.weight": torch.ones(256),
                "lm_head.weight": torch.ones(16,256), "model.visual.layers.0.mlp.up_proj.weight": torch.ones(4,2),
                key: torch.arange(256).repeat(256,1).bfloat16(), gate: torch.randn(8,256).bfloat16()}
        save_file(data, src)
        for mode in packing.TEXT_FORMATS:
            plan = packing.prepare(self.model, [cfg, src], mode, component="text_encoder")
            self.assertEqual(plan.preserved, {"BF16":1})
            self.assertEqual(plan.summary["count"],1)
            dest = self.directory / mode
            packing_writer.write(self.model, plan, dest)
            saved = load_file(dest / plan.filename)
            self.assertTrue(torch.equal(data[gate], saved[gate]))
            self.assertEqual(saved[key].element_size(),1)
            self.assertFalse(any("visual" in name or "lm_head" in name for name in saved))
        data[target+"out_proj.bias"] = torch.ones(256)
        save_file(data, src)
        with self.assertRaisesRegex(UserError, "偏置"):
            packing.prepare(self.model, [cfg, src], "fp8", component="text_encoder")

    def test_anima_preserves_last_text_mlp_without_aliasing_previous_copies(self):
        from lp_trainer.components.anima import assets

        model = REGISTRY.models["anima"]
        keep = {f"layers.27.mlp.{name}_proj.weight" for name in ("gate", "up", "down")}
        keys = keep | {"layers.27.self_attn.q_proj.weight", "layers.26.mlp.up_proj.weight"}
        shape = (64, 256)
        values = {"model." + k: torch.randn(shape, dtype=torch.bfloat16) for k in keys}
        src = self.directory / "anima.safetensors"
        save_file(values, src)
        with patch.object(assets, "qwen_shapes", return_value=dict.fromkeys(keys, shape)):
            for mode in packing.TEXT_FORMATS:
                with self.subTest(mode=mode):
                    old = packing._signature(model.id, mode, [src], "text_encoder")
                    plan = packing.prepare(model, [src], mode, component="text_encoder")
                    self.assertEqual(plan.summary["count"], 2)
                    self.assertEqual(plan.summary["preserved"], {"BF16": 3})
                    self.assertEqual(plan.summary["protected"], sorted(keep))
                    self.assertNotEqual(plan.signature[:10], old[:10])
                    dest = self.directory / mode
                    packing_writer.write(model, plan, dest)
                    state = load_file(dest / plan.filename)
                    for key, v in values.items():
                        if key.removeprefix("model.") in keep:
                            self.assertEqual(v.dtype, state[key].dtype)
                            self.assertTrue(torch.equal(v, state[key]))
                        else:
                            self.assertEqual(state[key].element_size(), 1)
                    with self.assertRaisesRegex(UserError, "二次量化"):
                        packing.prepare(model, [dest / plan.filename], mode, component="text_encoder")

    def test_two_shards_reopen_and_match_on_load_including_qkv(self):
        paths, weights = self.make()
        initial = [sha256(p) for p in paths]
        for mode in ("int8", "fp8"):
            with self.subTest(mode=mode):
                root = self.directory / mode
                plan = packing.prepare(self.model, paths, mode)
                self.assertFalse(root.exists())
                self.assertEqual(plan.summary["count"], 6)
                self.assertEqual(plan.summary["matrices"], 4)
                self.assertEqual(plan.summary["source"], {"BF16": 2, "FP16": 3, "FP32": 1})
                updates = []
                with patch.object(packing_writer, "_ELEMENTS", 48):
                    report = packing_writer.write(self.model, plan, root, lambda p, **k: updates.append((p, k)))
                path = root / plan.filename
                self.assertEqual(path.stat().st_size, plan.summary["output_bytes"])
                self.assertEqual(updates[-1][0], "verifying")
                self.assertEqual(updates[-2][1]["done"], path.stat().st_size)
                self.assertLess(report["relative_rmse"], .035)
                self.assertEqual(report["matrices"], 4)
                state = load_file(path)
                self.assertTrue(torch.equal(state["video_embedder.weight"], weights["video_embedder.weight"]))
                self.assertTrue(torch.equal(state["text_embedder.proj.weight"], weights["text_embedder.proj.weight"]))
                qkv = "layers.0.proj.qkv.weight"
                codes, steps = compress(weights[qkv], mode)
                scale = "scale_weight" if mode == "fp8" else "weight_scale"
                self.assertTrue(torch.equal(state[qkv].view(torch.uint8), codes.view(torch.uint8)))
                self.assertTrue(torch.equal(state["layers.0.proj.qkv." + scale], steps))
                packed_paths = [root / "config.json", path]
                part = self.model.inspect_transformer(packed_paths)
                # Setting the opposite runtime storage must not requantize.
                actual = assign(tiny_module(), part, "transformer", dtype=torch.float32,
                                storage="fp8" if mode == "int8" else "int8")
                original = self.model.inspect_transformer(paths)
                expected = assign(tiny_module(), original, "transformer", dtype=torch.float32, storage=mode)
                for name, layer in expected.layers[0].proj.items():
                    other = actual.layers[0].proj[name]
                    x = torch.randn(2, layer.in_features, requires_grad=True)
                    y, z = layer(x), other(x)
                    self.assertTrue(torch.equal(y, z))
                    self.assertTrue(torch.equal(torch.autograd.grad(y.sum(), x)[0],
                                                torch.autograd.grad(z.sum(), x)[0]))
                with self.assertRaisesRegex(UserError, "二次量化"):
                    packing.prepare(self.model, packed_paths, "int8")
                with self.assertRaises(FileExistsError):
                    packing_writer.write(self.model, plan, root)
        self.assertEqual(initial, [sha256(p) for p in paths])

    def test_four_bit_copy_has_exact_size_and_is_chunk_independent(self):
        from lp_trainer.models.nvfp4_storage import PackedProjection

        paths, weights = self.make(128)
        stamps = [sha256(p) for p in paths]
        plan = packing.prepare(self.model, paths, "nvfp4")
        self.assertEqual(plan.summary["precision"], "NVFP4")
        self.assertEqual(plan.summary["count"], 6)
        self.assertEqual(plan.summary["matrices"], 4)
        files = []
        for limit in (2**21, 19 * 128):
            root = self.directory / str(limit)
            with patch.object(packing_writer, "_ELEMENTS", limit):
                summary = packing_writer.write(self.model, plan, root)
            self.assertLess(summary["relative_rmse"], .12)
            self.assertEqual(summary["matrices"], 4)
            path = root / plan.filename
            self.assertEqual(path.stat().st_size, plan.summary["output_bytes"])
            files.append(path)
        self.assertEqual(sha256(files[0]), sha256(files[1]))
        self.assertEqual(stamps, [sha256(p) for p in paths])
        state = load_file(files[0])
        for raw, w in weights.items():
            if ".proj." not in raw or raw.startswith("text_embedder."):
                self.assertTrue(torch.equal(w, state[raw]))
                continue
            rows, cols = w.shape
            self.assertEqual(state[raw].dtype, torch.uint8)
            self.assertEqual(state[raw].shape, (rows, cols // 2))
            self.assertEqual(state[raw + "_scale"].dtype, torch.float8_e4m3fn)
            self.assertEqual(state[raw + "_scale"].shape, (rows, cols // 16))
            self.assertEqual(state[raw + "_scale_2"].shape, ())
            self.assertEqual(state[raw + "_scale_2"], w.float().abs().amax() / 2688)
            layer = PackedProjection(state[raw], dtype=torch.float32, block_scale=state[raw + "_scale"],
                                     tensor_scale=state[raw + "_scale_2"])
            restored = layer.matrix("cpu", torch.float32)
            self.assertLess(torch.norm(restored - w.float()) / torch.norm(w.float()), .105)
            if raw.endswith(".o.weight"):
                self.assertEqual(torch.count_nonzero(restored[0]), 0)
        with self.assertRaisesRegex(UserError, "二次量化"):
            packing.prepare(self.model, [files[0].parent / "config.json", files[0]], "fp8")

    def test_nvfp4_on_load_matches_persisted_codes_including_a_shared_qkv_scale(self):
        from lp_trainer.models import nvfp4_load
        from lp_trainer.models.nvfp4_storage import PackedProjection
        from tests.test_nvfp4_storage import tiny_moss as aligned_model

        paths, _ = self.make(128)
        original = self.model.inspect_transformer(paths)
        initial = [sha256(p) for p in paths]
        plan = packing.prepare(self.model, paths, "nvfp4")
        output = self.directory / "packed"
        packing_writer.write(self.model, plan, output)
        persisted = self.model.inspect_transformer([output / "config.json", output / plan.filename])
        # Force an odd row boundary inside a QKV tile and leave the projection on the host.
        with patch.object(nvfp4_load, "_ELEMENTS", 19 * 128):
            direct = assign(aligned_model(128), original, "transformer", dtype=torch.bfloat16, storage="nvfp4",
                            on_cpu=("layers.0.proj.",))
        saved = assign(aligned_model(128), persisted, "transformer", dtype=torch.bfloat16, storage="native")
        for key, layer in direct.layers[0].proj.items():
            ref = saved.layers[0].proj[key]
            self.assertIsInstance(layer, PackedProjection)
            for attr in ("factor", "block", "weight"):
                self.assertTrue(torch.equal(getattr(layer, attr), getattr(ref, attr)), (key, attr))
            x = torch.randn(3, layer.in_features, requires_grad=True)
            result, expected = layer(x), ref(x)
            self.assertTrue(torch.equal(result, expected))
            self.assertTrue(torch.equal(torch.autograd.grad(result.sum(), x)[0],
                                        torch.autograd.grad(expected.sum(), x)[0]))
        self.assertTrue(torch.equal(direct.video_embedder.weight, saved.video_embedder.weight))
        self.assertEqual(initial, [sha256(p) for p in paths])

    def test_four_bit_width_and_non_finite_bounds(self):
        paths, _ = self.make()
        with self.assertRaisesRegex(UserError, "NVFP4"):
            packing.prepare(self.model, paths, "nvfp4")
        paths, _ = self.make(128, bad=True)
        plan = packing.prepare(self.model, paths, "nvfp4")
        with self.assertRaisesRegex(UserError, "非有限"):
            packing_writer.write(self.model, plan, self.directory / "nonfinite")

    def test_six_bit_grouped_roundtrip_preserves_sources_and_zero_rows(self):
        from lp_trainer.models.quant import unpack_w6

        inputs, originals = self.make(256)
        stamps = [sha256(p) for p in inputs]
        plan = packing.prepare(self.model, inputs, "w6a8")
        self.assertEqual(plan.summary["precision"], "W6A8 ConvRot")
        self.assertEqual(plan.summary["count"], 6)
        self.assertLess(plan.file_size, packing.prepare(self.model, inputs, "int8").file_size)
        self.assertGreater(plan.file_size, packing.prepare(self.model, inputs, "nvfp4").file_size)
        copies = []
        for size in (2**21, 256*19):
            dest = self.directory / str(size)
            with patch.object(packing_writer, "_ELEMENTS", size):
                report = packing_writer.write(self.model, plan, dest)
            self.assertLess(report["relative_rmse"], .03)
            self.assertEqual(report["matrices"], 4)
            copies.append(dest / plan.filename)
            self.assertEqual(copies[-1].stat().st_size, plan.file_size)
        self.assertEqual(sha256(copies[0]), sha256(copies[-1]))
        self.assertEqual(stamps, [sha256(p) for p in inputs])
        saved = load_file(copies[0])
        for name, original in originals.items():
            if not name.startswith("layers."):
                self.assertTrue(torch.equal(saved[name], original))
                continue
            rows, cols = original.shape
            w = saved[name]
            groups = saved[name + "_s_rel"]
            scales = saved[name + "_s_channel"]
            self.assertEqual(w.shape, (rows, cols*3//4))
            self.assertEqual(w.dtype, torch.int8)
            self.assertEqual(groups.dtype, torch.float8_e4m3fn)
            self.assertEqual(groups.shape, (rows, cols//16))
            self.assertEqual(scales.dtype, torch.float32)
            self.assertEqual(scales.shape, (rows,))
            restored = rotate_groups(unpack_w6(w, groups) * scales[:, None], 256)
            self.assertLess((restored - original.float()).norm() / original.float().norm(), .03)
            if name.endswith(".o.weight"):
                self.assertEqual(restored[0].abs().max(), 0.)
        with self.assertRaisesRegex(UserError, "二次量化"):
            packing.prepare(self.model, [inputs[0], copies[0]], "w6a8")

    def test_convrot_transform_and_scale_are_reversible_with_error_bound(self):
        paths, weights = self.make(256)
        root = self.directory / "rotated"
        plan = packing.prepare(self.model, paths, "int8_convrot")
        report = packing_writer.write(self.model, plan, root)
        self.assertLess(report["relative_rmse"], .02)
        saved = load_file(root / plan.filename)
        prefix = "layers.0.proj.ffn_down."
        key = prefix + "weight"
        stored = saved[key].float() * saved[prefix + "weight_scale"]
        rotated = rotate_groups(weights[key], 256)
        self.assertTrue((torch.abs(stored - rotated) <= .5001 * saved[prefix + "weight_scale"]).all())
        x = torch.randn(3, 512)
        a = rotate_groups(x, 256) @ stored.T
        b = x @ weights[key].T
        self.assertLess((a - b).norm() / b.norm(), .02)

    def test_refuse_changed_nonfinite_or_already_quantized(self):
        inputs, _ = self.make()
        with self.assertRaisesRegex(UserError, "256 列"):
            packing.prepare(self.model, inputs, "int8_convrot")
        with self.assertRaisesRegex(UserError, "256 列"):
            packing.prepare(self.model, inputs, "w6a8")
        with self.assertRaises(UserError):
            packing.prepare(self.model, inputs, "w4")
        plan = packing.prepare(self.model, inputs, "int8")
        current = inputs[1].stat().st_mtime_ns + 10**9
        os.utime(inputs[1], ns=(current, current))
        with self.assertRaisesRegex(UserError, "源文件"):
            packing_writer.write(self.model, plan, self.directory / "new")
        self.assertFalse((self.directory / "new").exists())
        inputs, _ = self.make(bad=True)
        plan = packing.prepare(self.model, inputs, "fp8")
        with self.assertRaisesRegex(UserError, "非有限"):
            packing_writer.write(self.model, plan, self.directory / "bad")
        save_file(tiny_moss(), inputs[1])
        with self.assertRaisesRegex(UserError, "二次量化"):
            packing.prepare(self.model, inputs[:2], "int8")
