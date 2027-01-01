"""Static Krea 2 plans, training scopes, shape contracts and placement. No model downloads."""

import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lp_trainer import config
from lp_trainer.components import registry
from lp_trainer.components.krea2 import MODELS
from lp_trainer.components.krea2.assets import REPO, check_headers
from lp_trainer.components.krea2.memory import placement
from lp_trainer.components.krea2.spec import (
    DEPTH,
    PATHS,
    WIDTH,
    dit_key,
    dit_shapes,
    text_shapes,
    validate_fast_int8,
)
from lp_trainer.components.krea2.tokens import PREFIX, SUFFIX, checked_ids
from lp_trainer.files import UserError
from lp_trainer.models import scope

K2 = MODELS[0]


class KreaConfiguration(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = self.root / "data"
        self.data.mkdir()
        self.enterContext(patch.dict(os.environ, {
            "HF_HOME": str(self.root / "hf"), "LP_TRAINER_MODELS": "", "HF_HUB_OFFLINE": "1",
        }))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network")))

    def cfg(self, adapter="lora", **kwargs):
        return config.parse({"schema_version": 1, "components": {"base_model": "krea2", "adapter": adapter},
                             "data": {"directory": str(self.data)}, **kwargs}, self.root)

    def test_defaults_and_example(self):
        cfg = self.cfg()
        self.assertEqual(cfg["training"]["time_shift"], 2.5)
        self.assertEqual(cfg["runtime"]["base_storage"], "native")
        self.assertTrue(cfg["runtime"]["auto_offload"])
        self.assertEqual(cfg["sample"]["steps"], 28)
        self.assertEqual(cfg["sample"]["guidance"], 5.5)
        self.assertNotIn("skip_layer", cfg["sample"])
        self.assertNotIn("mod_rank", cfg["lora"])
        demo = Path(__file__).parents[1] / "examples" / "config.krea2.toml"
        example = tomllib.loads(demo.read_text(encoding="utf8"))
        example["model"] = {"offline": True}
        example["data"]["directory"] = str(self.data)
        example["runtime"]["cache_dir"] = str(self.root / "cache")
        example["output"]["parent"] = str(self.root / "outputs")
        example_cfg = config.parse(example, self.root)
        self.assertEqual(len(K2.targets(example_cfg, {}, example_cfg["lora"])), 50)

    def test_targets_and_rank_groups(self):
        schema = K2.projection_schema()
        self.assertEqual(schema["depth"], 28)
        self.assertEqual(schema["targets"]["all"], list(PATHS))
        for adapter in ("lora", "lokr", "loha", "boft"):
            cfg = self.cfg(adapter)
            selection = registry.REGISTRY.resolve(cfg)
            layout = selection.layout(cfg, {})
            self.assertEqual(len(layout), 28 * 8)
            self.assertEqual(layout["transformer_blocks.0.attn.to_k"], (6144, 1536))
            self.assertEqual(layout["transformer_blocks.27.ff.down"], (16384, 6144))
            self.assertEqual(len(selection.adapter.projection_export(cfg[adapter], layout).shapes), 224)
        grouped = self.cfg(lora={"groups": [
            {"blocks": [10, 27], "targets": "qv", "rank": 4},
            {"blocks": [27], "targets": "custom", "projections": ["ffn_gate"], "learning_rate": 0.0003},
        ]})
        layout = K2.targets(grouped, {}, grouped["lora"])
        self.assertEqual(len(layout), 5)
        self.assertEqual(layout.overrides["transformer_blocks.10.attn.to_v"]["rank"], 4)
        self.assertEqual(layout.overrides["transformer_blocks.27.ff.gate"]["learning_rate"], .0003)

    def test_illegal_scope_is_rejected_before_allocation(self):
        for args in (dict(lora={"blocks": [28]}), dict(lokr={"blocks": [27, 27]}, adapter="lokr"),
                     dict(lora={"targets": "custom", "projections": ["ffn_up_gate"]}),
                     dict(lora={"groups": [{"targets": "attention"}, {"targets": "qv"}]}),
                     dict(runtime={"offload_blocks": 29}), dict(sample={"skip_layer": 3}),
                     dict(data={"directory": str(self.data), "max_tokens": 4})):
            with self.subTest(args), self.assertRaises(UserError):
                self.cfg(**args)

    def test_local_offline_no_substitution_and_explicit_override(self):
        root = self.root / "models"
        for sub in ("diffusion_models", "vae", "text_encoders", "tokenizer"):
            (root / sub).mkdir(parents=True)
        for name in ("diffusion_models/krea2_raw.safetensors", "vae/qwen_image_vae.safetensors",
                     "text_encoders/qwen3VL-Modified-4b.safetensors", "tokenizer/tokenizer.json"):
            (root / name).touch()
        cfg = self.cfg()["model"]
        with scope.limited_to([root, self.root / "hf"]):
            plan = K2.plan(cfg)
            self.assertEqual(list(plan.missing), ["text_encoder/qwen3vl_4b_bf16.safetensors"])
            self.assertIn("krea2_raw.safetensors", str(plan.sources["transformer"][0]))
            self.assertTrue(plan.strict)
            with self.assertRaisesRegex(UserError, "严格离线"):
                K2.resolve(cfg, plan=plan, full=False, acquire=True)
            te = root / "text_encoders/qwen3VL-Modified-4b.safetensors"
            cfg["text_encoder"] = str(te)
            self.assertEqual(K2.plan(cfg).sources["text_encoder"], [te])
            with self.assertRaises(UserError):
                K2.resolve(cfg, full=False)

    def test_pinned_sources_and_local_qwen_directory(self):
        model = self.cfg()["model"]
        root = Path(model["root"])
        source = root / "Qwen3-VL-4B-Instruct"
        source.mkdir(parents=True)
        for file in ("model.safetensors", "model.safetensors.index.json", "tokenizer.json"):
            (source / file).touch()
        with scope.limited_to([self.root]):
            plan = K2.plan(model)
        self.assertEqual(plan.sources["tokenizer"], [source / "tokenizer.json"])
        self.assertEqual(plan.sources["text_encoder"], [source / "model.safetensors"])
        self.assertEqual(plan.repo["id"], "krea/Krea-2-Raw")
        self.assertEqual(len(REPO["revision"]), 40)
        for asset in REPO["files"].values():
            self.assertRegex(asset.get("revision", REPO["revision"]), r"^[0-9a-f]{40}$")
            self.assertTrue(asset.get("sha256") or asset.get("git"))
        self.assertFalse(Path(plan.cache).exists())

    def test_accurate_text_cache_identity_and_shape(self):
        cfg = self.cfg()
        parts = {k: {"digest": k} for k in ("vae", "transformer", "text_encoder", "tokenizer")}
        keys = K2.cache_keys(cfg, parts)
        parts["transformer"]["digest"] = "another"
        other = K2.cache_keys(cfg, parts)
        self.assertEqual(keys.latents, other.latents)
        self.assertNotEqual(keys.text, other.text)
        sample = {"bucket": [512, 768], "text_tokens": 7}
        for kind, shape in (("text", [7, 6144]), ("mask", [1, 48, 32]), ("latents", [64, 48, 32])):
            self.assertTrue(K2.valid_shape(cfg, parts, sample, kind, shape))
        for invalid in ([7, 12, 2560], [7, 30720], [6, 6144], [0, 6144]):
            self.assertFalse(K2.valid_shape(cfg, parts, sample, "text", invalid))
        cfg["data"]["max_tokens"] = 6
        self.assertFalse(K2.valid_shape(cfg, parts, sample, "text", [7, 6144]))

    def test_token_budget_is_the_cached_dit_length(self):
        cfg = self.cfg()
        cfg["data"]["caption_dropout"] = .1
        row = dict(prompt="abc", image="x.png", caption="x.txt", flip=False, bucket=[512, 768])
        tok = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=list(range(len(text)))))
        with patch("lp_trainer.components.krea2.from_part", return_value=tok):
            report = K2.measure_tokens(cfg, {"tokenizer": {}}, [row], bind=True)
        self.assertEqual(report["longest"], 8)
        self.assertEqual(report["template_suffix"], 5)
        self.assertEqual(report["empty"], len(SUFFIX))
        self.assertEqual(row["text_tokens"], 8)
        self.assertEqual(row["image_tokens"], 32 * 48)
        self.assertEqual(len(checked_ids(tok, row, 8)), len(PREFIX) + 8)
        with self.assertRaisesRegex(UserError, "超出"):
            checked_ids(tok, row, 7)
        with self.assertRaisesRegex(UserError, "不一致"):
            checked_ids(tok, dict(row, text_tokens=9), 0)

    def test_bounded_previews_respect_suffix_but_not_training_histogram_or_legacy_manifest(self):
        from lp_trainer.data.samples import measure_captions

        cfg = self.cfg()
        cfg["data"].update(caption_dropout=0, max_tokens=11)
        cfg["sample"].update(prompts=["sunny"], guidance=2., negative_prompt="cloudy")
        row = dict(prompt="cat", image="x.png", caption="x.txt", flip=False, bucket=[512, 512])
        tok = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=list(range(len(text)))))
        with patch("lp_trainer.components.krea2.from_part", return_value=tok):
            report, conditions = measure_captions(K2, cfg, {"tokenizer": {}}, [row])
            self.assertEqual(report["longest"], 8)
            self.assertEqual(report["maximum"], 8)
            self.assertNotIn("text_tokens", row)
            self.assertNotIn("text_tokens", conditions["0"])
            cfg["data"]["max_tokens"] = 10
            with self.assertRaisesRegex(UserError, "sample/negative.+11.+max_tokens=10"):
                measure_captions(K2, cfg, {"tokenizer": {}}, [row], report=True)
            cfg["sample"]["guidance"] = 1.
            cfg["data"]["max_tokens"] = 9
            with self.assertRaisesRegex(UserError, "sample/0.+10.+max_tokens=9"):
                measure_captions(K2, cfg, {"tokenizer": {}}, [row])

    def test_memory_estimate_accounts_for_projection_compression_and_pin_budget(self):
        cfg = self.cfg()
        rows = [dict(bucket=(512, 512), repeats=1)]
        trainable = 1_000_000
        original = K2.estimate(cfg, {"transformer": {}}, rows, trainable, 100)
        cfg["runtime"]["base_storage"] = "int8"
        compressed = K2.estimate(cfg, {"transformer": {}}, rows, trainable, 100)
        self.assertEqual(len(original["layer_bytes"]), DEPTH)
        self.assertLess(compressed["resident_model_bytes"], .53 * original["resident_model_bytes"])
        self.assertEqual(original["fixed_bytes"], compressed["fixed_bytes"])
        gib = 2**30
        for budget, room in ((original, 24 * gib), (compressed, 10 * gib)):
            rt = dict(cfg["runtime"], compute_mode="fast_bf16",
                      base_storage="native" if budget is original else "int8")
            n, need, device, pinned, staged = placement(budget, rt, 13 * gib, room)
            self.assertGreater(n, 2)
            self.assertTrue(staged)
            self.assertLessEqual(pinned + sum(budget["layer_bytes"][:n]) + 2*gib, room)
            self.assertLessEqual(need + device, 13 * gib)
            for options in ({"kernel_mode": "legacy"}, {"compute_mode": "deterministic"},
                            {"weight_prefetch": "off"}):
                self.assertEqual(placement(budget, dict(rt, **options), 13*gib, room)[2:], (0, 0, False))
            self.assertEqual(placement(budget, rt, 13 * gib, 5 * gib)[2:], (0, 0, False))
            self.assertEqual(placement(budget, rt, 13 * gib, 0)[2:], (0, 0, False))
            exact = dict(rt, auto_offload=False)
            self.assertEqual(placement(budget, exact, 13 * gib, 5 * gib)[0], 0)


class KreaKeys(unittest.TestCase):
    def test_windows_streaming_uses_individual_reads_and_supports_old_safetensors(self):
        from lp_trainer.models import weights

        with patch.object(weights.sys, "platform", "win32"), patch.object(weights, "safe_open") as opening:
            weights._reader("raw", True)
            self.assertEqual(opening.call_args.kwargs["backend"], "pread")
            weights._reader("raw", False)
            self.assertNotIn("backend", opening.call_args.kwargs)
            opening.side_effect = [TypeError("unexpected keyword argument 'backend'"), "legacy"]
            self.assertEqual(weights._reader("raw", True), "legacy")
            opening.side_effect = TypeError("invalid input")
            with self.assertRaisesRegex(TypeError, "invalid input"):
                weights._reader("raw", True)

    def test_combined_model_does_not_read_unused_tensor_payloads(self):
        import torch

        from lp_trainer.components.krea2.backbone import _items

        image = "blocks.23.mod.lin"
        fusion = "txtfusion.refiner_blocks.0.mlp.down.weight"
        with patch("lp_trainer.models.weights.safe_open") as opening:
            reader = opening.return_value.__enter__.return_value
            reader.keys.return_value = [image, fusion]
            reader.get_tensor.return_value = torch.ones(6)
            part = {"shards": ["combined.safetensors"]}
            for text, expected in ((False, image), (True, fusion)):
                values = list(_items(part, text=text, device="cpu", dtype=torch.float32))
                reader.get_tensor.assert_called_once_with(expected)
                reader.get_tensor.reset_mock()
                self.assertEqual(values[0][0], dit_key(expected))

    def test_official_and_diffusers_layouts_are_shape_checked(self):
        headers = {key: (list(shape), "BF16") for key, shape in dit_shapes().items()}
        self.assertEqual(len(headers), 430)
        self.assertEqual(check_headers("transformer", headers, {})["num_layers"], 28)
        examples = {
            "diffusion_model.blocks.0.attn.wv.weight": "transformer_blocks.0.attn.to_v.weight",
            "blocks.1.attn.wo.weight": "transformer_blocks.1.attn.to_out.0.weight",
            "blocks.23.mod.lin": "transformer_blocks.23.scale_shift_table",
            "txtfusion.layerwise_blocks.1.attn.qknorm.qnorm.scale":
                "text_fusion.layerwise_blocks.1.attn.norm_q.weight",
            "txtfusion.refiner_blocks.0.mlp.down.weight": "text_fusion.refiner_blocks.0.ff.down.weight",
            "last.modulation.lin": "final_layer.scale_shift_table",
            "tmlp.0.weight": "time_embed.linear_1.weight",
        }
        for raw, name in examples.items():
            self.assertEqual(dit_key(raw), name)
            headers[raw] = headers.pop(name)
        headers["blocks.23.mod.lin"] = ([6 * WIDTH], "BF16")
        check_headers("transformer", headers, {})
        with self.assertRaisesRegex(UserError, "重复映射"):
            check_headers("transformer", headers | {"first.weight": headers["img_in.weight"]}, {})
        headers["blocks.1.attn.wo.weight"] = ([32, 32], "BF16")
        with self.assertRaisesRegex(UserError, "不匹配"):
            check_headers("transformer", headers, {})

    def test_qwen_vision_tower_ignored_but_wrong_text_width_rejected(self):
        headers = {"model.language_model." + key: (list(shape), "BF16") for key, shape in text_shapes().items()}
        headers["model.visual.unused"] = ([7], "F32")
        self.assertEqual(check_headers("text_encoder", headers, {})["hidden_size"], 2560)
        headers["model.language_model.embed_tokens.weight"] = ([151936, 4096], "BF16")
        with self.assertRaisesRegex(UserError, "不匹配"):
            check_headers("text_encoder", headers, {})

    def test_fast_int8_rejects_mixed_sources(self):
        with self.assertRaisesRegex(UserError, "INT8"):
            validate_fast_int8({}, "native")
        validate_fast_int8({}, "int8")
        part = {"quantization": {"blocks.17.attn.wq.weight": {"format": "float8_e4m3fn"}}}
        with self.assertRaisesRegex(UserError, "INT8"):
            validate_fast_int8(part, "int8")
