"""Offline contracts, projection ownership and token budgeting for Anima Base."""

import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_trainer import config
from lp_trainer.components.anima import MODELS, assets, tokens
from lp_trainer.components.anima.spec import adapter_shapes, dit_shapes, qwen_shapes
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError
from lp_trainer.models.qwen_vae_spec import check_headers, vae_shapes
from lp_trainer.models.scope import limited_to

ANIMA = MODELS[0]


class AnimaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / "images").mkdir()

    def parse(self, method="lora", **extra):
        raw = dict(schema_version=1, components=dict(base_model="anima", adapter=method),
                   data=dict(directory="images"), **extra)
        return config.parse(raw, self.root)

    def test_defaults_and_projection_policy(self):
        cfg = self.parse()
        self.assertIs(REGISTRY.get("anima"), ANIMA)
        self.assertEqual((cfg["lora"]["rank"], cfg["lora"]["alpha"]), (32, 32.))
        self.assertEqual(cfg["training"]["learning_rate"], 2e-5)
        self.assertNotIn("mod_rank", cfg["lora"])
        sel = REGISTRY.resolve(cfg)
        layout = sel.layout(cfg, {})
        self.assertEqual(len(layout), 280)
        self.assertEqual(sel.adapter.parameter_count(cfg["lora"], layout), 45875200)
        expected = dit_shapes()
        for name, dims in layout.items():
            self.assertEqual(expected[name + ".weight"], dims[::-1])
            self.assertNotIn("llm_adapter", name)
        self.assertEqual(layout.export_names["blocks.27.self_attn.output_proj"],
                         "lora_unet_blocks_27_self_attn_output_proj")
        cfg = self.parse("lokr", lokr=dict(blocks=[2], targets="cross_attention"))
        layout = REGISTRY.resolve(cfg).layout(cfg, {})
        self.assertEqual(len(layout), 4)
        self.assertEqual(layout["blocks.2.cross_attn.k_proj"], (1024, 2048))
        self.assertEqual(layout["blocks.2.cross_attn.output_proj"], (2048, 2048))

    def test_groups_and_invalid_parameters(self):
        groups = [dict(blocks=[0], targets="ffn", rank=4),
                  dict(blocks=[0], targets="cross_attention", rank=8)]
        cfg = self.parse(lora=dict(groups=groups))
        layout = REGISTRY.resolve(cfg).layout(cfg, {})
        self.assertEqual(len(layout), 6)
        self.assertEqual(layout.overrides["blocks.0.mlp.layer2"]["rank"], 4)
        for raw in (
            dict(lora=dict(groups=groups + [dict(blocks=[0], targets="attention")])),
            dict(lora=dict(blocks=[28])),
            dict(lora=dict(targets="custom", projections=["ffn_up_gate"])),
            dict(lora=dict(mod_rank=2)),
            dict(runtime=dict(compute_mode="fast_int8", base_storage="native")),
            dict(runtime=dict(offload_blocks=29)),
            dict(training=dict(timestep="moss")),
        ):
            with self.subTest(raw=raw), self.assertRaises(UserError):
                self.parse(**raw)

    def test_offline_comfy_split_aliases_and_scope(self):
        models = self.root / "models"
        text = self.root / "comfy/text_encoders"
        paths = [models / name for name in (
            "diffusion_models/anima_baseV10.safetensors", "clip/anima_baseV10_txt.safetensors",
            "vae/qwen_image_vae.safetensors",
        )]
        paths.extend(text / name for name in (
            "qwen25_tokenizer/vocab.json", "qwen25_tokenizer/merges.txt",
            "qwen25_tokenizer/tokenizer_config.json", "t5_tokenizer/tokenizer.json",
        ))
        for p in paths:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.touch()
        args = dict(root=str(models), offline=True, cache_dir=str(self.root / "cache"))
        with limited_to([models, text]), patch("socket.socket.connect", side_effect=AssertionError("network")):
            plan = ANIMA.plan(args)
            self.assertEqual(plan.summary()["download_bytes"], 0)
            self.assertEqual({p for files in plan.sources.values() for p in files}, set(paths))
            with self.assertRaisesRegex(UserError, "权重头"):
                ANIMA.resolve(args, full=False, acquire=True, plan=plan)
        with limited_to([models, self.root / "cache"]):
            plan = ANIMA.plan(args)
            self.assertEqual(set(plan.missing), set(assets.TOKENIZERS))
            with self.assertRaisesRegex(UserError, "严格离线"):
                ANIMA.resolve(args, full=False, acquire=True, plan=plan)
        self.assertFalse((self.root / "cache").exists())

    def test_header_shapes_and_cache_isolation(self):
        self.assertEqual(len(dit_shapes() | adapter_shapes()), 685)
        self.assertEqual(len(qwen_shapes()), 310)
        header = {k: (v, "BF16") for k, v in vae_shapes().items()}
        self.assertEqual(len(header), 194)
        self.assertTrue(check_headers(header)["original"])
        header["encoder.downsamples.5.time_conv.weight"] = ((1, 1, 1), "BF16")
        with self.assertRaisesRegex(UserError, "Qwen-Image"):
            check_headers(header)
        parts = {k: {"digest": k} for k in ("tokenizer", "transformer", "text_encoder", "vae")}
        cfg = self.parse()
        keys = ANIMA.cache_keys(cfg, parts)
        parts["transformer"]["digest"] = "other"
        changed = ANIMA.cache_keys(cfg, parts)
        self.assertNotEqual(keys.text, changed.text)
        self.assertEqual(keys.latents, changed.latents)
        cfg["training"]["precision"] = "fp32"
        self.assertNotEqual(keys.latents, ANIMA.cache_keys(cfg, parts).latents)
        row = dict(bucket=(640, 512), text_tokens=5)
        self.assertTrue(ANIMA.valid_shape(cfg, parts, row, "latents", [64, 32, 40]))
        self.assertFalse(ANIMA.valid_shape(cfg, parts, row, "text", [512, 1024]))

    def test_dual_token_count_budget_and_empty(self):
        from lp_trainer.data.encoding_plan import bind_batches

        cfg = self.parse(runtime=dict(text_encoder_batch_size=2))
        rows = [dict(prompt=p, text=p, image=p, flip=False, caption=p, bucket=[512, 512])
                for p in ("cat", "dog", "你好")]

        def encode(text):
            return [1] * len(text), [1, 1] if text else [1]

        with patch.object(tokens, "DualTokenizer", return_value=encode):
            stats = tokens.lengths({}, cfg, rows, bind=True)
        self.assertEqual(stats["maximum"], 2)
        self.assertEqual(stats["source_maximum"], 3)
        self.assertEqual(rows[0]["text_tokens"], 2)
        self.assertEqual(rows[0]["budget_text"], 512)
        self.assertEqual(rows[0]["image_tokens"], 1024)
        self.assertEqual(rows[2]["source_tokens"], 2)
        bind_batches(cfg, rows, {})
        self.assertEqual(rows[0]["text_batch"][2], 2)
        self.assertEqual(rows[2]["text_batch"][2], 1)
        tok = object.__new__(tokens.DualTokenizer)
        tok.limit = 2
        tok.qwen = SimpleNamespace(encode=lambda *_a, **_kw: SimpleNamespace(ids=[1, 2, 3]))
        tok.t5 = SimpleNamespace(encode=lambda _: SimpleNamespace(ids=[1]))
        with self.assertRaisesRegex(UserError, "Qwen3"):
            tok("long")

    def test_single_item_preflight_binds_both_lengths_once_including_previews(self):
        from PIL import Image

        from lp_trainer.data.samples import build_manifest
        from lp_trainer.validation import preflight

        cfg = self.parse()
        cfg["data"].update(resolution=64, caption_dropout=.1, caption_format="fixed", fixed_caption="cat")
        cfg["sample"].update(prompts=["cat", "preview"], guidance=4., negative_prompt="")
        Image.new("RGB", (64, 64)).save(self.root / "images/cat.png")
        parts = {k: {"digest": k} for k in ("tokenizer", "transformer", "text_encoder", "vae")}
        calls = []

        def encode(text):
            calls.append(text)
            return [2] * len(text), [1] * (530 if text == "preview" else (2 if text else 1))

        with patch.object(type(ANIMA), "resolve", return_value=parts), \
                patch.object(tokens, "DualTokenizer", return_value=encode) as factory:
            checked = preflight(cfg, verify_files=True)
            factory.assert_called_once()
            self.assertCountEqual(calls, ["cat", "preview", ""])
            actual = checked.manifest
            self.assertEqual(checked.token_stats["source_maximum"], 3)
            self.assertEqual(checked.token_stats["context_floor"], 512)
            self.assertEqual(checked.token_stats["maximum"], 2)
            self.assertEqual(checked.estimates["microbatch_token_rows"], 528)
            row = actual["samples"][0]
            self.assertEqual((row["source_tokens"], row["text_tokens"], row["budget_text"]), (3, 2, 512))
            self.assertEqual(row["text"], actual["conditions"]["0"]["text"])
            self.assertEqual(actual["conditions"]["1"]["text_tokens"], 530)
            self.assertEqual(actual["conditions"]["negative"]["source_tokens"], 0)
            self.assertEqual(actual["conditions"]["empty"]["text_tokens"], 1)
            self.assertEqual(actual, build_manifest(cfg, parts))
            cfg["data"]["max_tokens"] = 2
            self.assertFalse(ANIMA.valid_shape(cfg, parts, row, "text", [2, 1024]))
            self.assertTrue(ANIMA.valid_shape(cfg, parts, actual["conditions"]["empty"], "text", [1, 1024]))

    def test_single_tokenizer_models_keep_lazy_binding(self):
        from lp_trainer.data.samples import measure_captions

        cfg = self.parse()
        cfg["sample"].update(prompts=["sky"], guidance=1.)
        for name in ("moss_image_base", "krea2"):
            model = REGISTRY.get(name)
            with self.subTest(name=name), patch.object(type(model), "measure_tokens") as measure:
                rows = [dict(prompt="cat")]
                report, conds = measure_captions(model, cfg, {}, rows)
                self.assertIsNone(report)
                self.assertEqual(conds, {"0": dict(image="sample/0", caption="sample/0", prompt="sky")})
                measure.assert_not_called()
                measure_captions(model, cfg, {}, rows, report=True)
                measure.assert_called_once_with(cfg, {}, rows, bind=False, check=None)

    def test_invalid_tokenizer_metadata_is_rejected(self):
        paths = [self.root / n for n in ("tokenizer_config.json", "vocab.json", "merges.txt", "tokenizer.json")]
        paths[0].write_text('{"added_tokens_decoder": {"151643": null}}', encoding="utf8")
        paths[-1].write_text("{}", encoding="utf8")
        with self.assertRaisesRegex(UserError, "Qwen3"):
            tokens.validate(paths)

    def test_memory_budget_and_documented_example(self):
        recipe = Path(__file__).resolve().parents[1] / "examples/config.anima.toml"
        payload = recipe.read_text(encoding="utf8").replace("D:/LP-Demo/datasets/study", "images")
        raw = tomllib.loads(payload.replace("D:/LP-Demo", ".").replace("D:/ComfyUI", "."))
        cfg = config.parse(raw, self.root)
        sel = REGISTRY.resolve(cfg)
        rows = [dict(bucket=[1024, 1024], repeats=1)]
        layout = sel.layout(cfg, {})
        native = sel.estimate(cfg, {}, rows, layout, tokens=3)
        self.assertEqual(native["resident_model_bytes"], 3912810496)
        self.assertEqual(native["microbatch_token_rows"], 4608)
        cfg["runtime"]["base_storage"] = "int8"
        packed = sel.estimate(cfg, {}, rows, layout)
        self.assertLess(packed["resident_model_bytes"], native["resident_model_bytes"])
        cfg["runtime"]["offload_blocks"] = 28
        paged = sel.estimate(cfg, {}, rows, layout)
        self.assertEqual(paged["resident_model_bytes"], packed["fixed_bytes"])
