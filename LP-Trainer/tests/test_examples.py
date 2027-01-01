"""Keep the documented recipes executable using tiny, isolated model fixtures."""

import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from lp_trainer.cli import main
from tests.fixtures import tiny_pipeline


class ExampleTests(unittest.TestCase):
    def test_examples_validate_without_network_or_output(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            # Keep all selectable block indices while using tiny random projections.
            tiny_pipeline(root, depth=42)
            # Real MOSS wraps even the empty condition used for caption dropout.
            (root / "model/tokenizer/chat_template.jinja").write_text(
                "user:{{ messages[0]['content'] }}", encoding="utf8")
            base = root / "models/MOSS-Image-Base"
            shutil.copytree(root / "model", base)
            for folder in ("demo-8", "subject", "landscape", "study"):
                shutil.copytree(root / "data", root / "datasets" / folder)
            for src, dst in (("transformer", "diffusion_models/mossImage_sft_qkv_pruned_int8c"),
                             ("text_encoder", "text_encoders/qwen3.5_9b_w4a8_gptq"),
                             ("vae", "vae/flux2-vae")):
                target = root / "models" / (dst + ".safetensors")
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(base / src / "model.safetensors", target)
            shutil.copyfile(base / "transformer/model.safetensors",
                            root / "models/diffusion_models/moss-image-base-dit-int8-convrot.safetensors")
            # New families have independent tensor layouts. Plan the documented local
            # paths without pretending the MOSS fixture is a compatible checkpoint.
            for rel in ("models/diffusion_models/anima-base-v1.0.safetensors",
                        "models/diffusion_models/krea2_raw.safetensors",
                        "models/text_encoders/qwen_3_06b_base.safetensors",
                        "models/vae/qwen_image_vae.safetensors",
                        "external/Qwen3-VL-4B-Instruct/model.safetensors",
                        "external/Qwen3-VL-4B-Instruct/tokenizer.json", "models/tokenizer/t5/tokenizer.json",
                        "models/tokenizer/qwen3/vocab.json", "models/tokenizer/qwen3/merges.txt",
                        "models/tokenizer/qwen3/tokenizer_config.json"):
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).touch()
            for example in examples.glob("*.toml"):
                config = root / example.name
                config.write_text(example.read_text(encoding="utf8").replace(
                    "D:/LP-Demo", root.as_posix()).replace("D:/ComfyUI", root.as_posix()).replace(
                    "D:/Models", (root / "external").as_posix()), encoding="utf8")
                family = example.name in ("config.anima.toml", "config.krea2.toml")
                cmd = "plan" if family or example.name.startswith("model.") else "check"
                stream = io.StringIO()
                with (self.subTest(file=example.name), redirect_stdout(stream),
                      patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
                      patch("socket.socket.connect", side_effect=AssertionError("network"))):
                    code = main([cmd, "--config", str(config)])
                    self.assertEqual(code, 0, stream.getvalue())
                    if family:
                        self.assertIn('"missing":[]', stream.getvalue().replace(" ", ""))
                        self.assertEqual(main(["dataset", "--config", str(config)]), 0, stream.getvalue())
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "cache").exists())
