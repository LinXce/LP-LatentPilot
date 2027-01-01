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
            for example in examples.glob("*.toml"):
                config = root / example.name
                config.write_text(example.read_text(encoding="utf8").replace(
                    "D:/LP-Demo", root.as_posix()).replace("D:/ComfyUI", root.as_posix()), encoding="utf8")
                cmd = "plan" if example.name.startswith("model.") else "check"
                stream = io.StringIO()
                with (self.subTest(file=example.name), redirect_stdout(stream),
                      patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
                      patch("socket.socket.connect", side_effect=AssertionError("network"))):
                    code = main([cmd, "--config", str(config)])
                    self.assertEqual(code, 0, stream.getvalue())
            self.assertFalse((root / "runs").exists())
            self.assertFalse((root / "cache").exists())
