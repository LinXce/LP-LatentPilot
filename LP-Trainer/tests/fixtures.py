"""Derive a tiny local pipeline from random weights, never from user assets."""

import json
from pathlib import Path

import torch
from PIL import Image
from safetensors.torch import save_file

from lp_trainer.models.moss import MossDiT

DIT = dict(_class_name="MOSSImageTransformer", latent_channels=8, dim=32,
           ffn_dim=48, num_heads=2, num_layers=2, freq_dim=16, text_dim=32,
           rope_base=10000.0)


def tiny_pipeline(root: Path, *, depth=2):
    from diffusers import AutoencoderKLFlux2
    from transformers import Qwen2Tokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    torch.manual_seed(123)
    model = root / "model"
    for name in ("transformer", "vae", "text_encoder", "tokenizer"):
        (model / name).mkdir(parents=True)
    dit = dict(DIT, num_layers=depth)
    (model / "transformer/config.json").write_text(json.dumps(dit), encoding="utf8")
    save_file(MossDiT(dit).state_dict(), model / "transformer/model.safetensors")
    vae_cfg = dict(_class_name="AutoencoderKLFlux2", block_out_channels=[8] * 4,
                   decoder_block_out_channels=[8] * 4, latent_channels=2, norm_num_groups=4,
                   layers_per_block=1, mid_block_add_attention=False)
    vae = AutoencoderKLFlux2(**{k: v for k, v in vae_cfg.items() if not k.startswith("_")})
    (model / "vae/config.json").write_text(json.dumps(vae_cfg), encoding="utf8")
    save_file(vae.state_dict(), model / "vae/model.safetensors")

    text_cfg = dict(model_type="qwen3_5_text", vocab_size=256, hidden_size=32,
                    intermediate_size=48, num_hidden_layers=1, num_attention_heads=1,
                    num_key_value_heads=1, head_dim=32, layer_types=["full_attention"],
                    rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                     "mrope_section": [2, 3, 3], "partial_rotary_factor": 1.0})
    text = Qwen3_5TextModel(Qwen3_5TextConfig(**text_cfg))
    (model / "text_encoder/config.json").write_text(json.dumps(text_cfg), encoding="utf8")
    save_file({"language_model." + k: v for k, v in text.state_dict().items()},
              model / "text_encoder/model.safetensors")
    tok = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, **{chr(i): i for i in range(33, 127)}})
    tok.chat_template = "{{ messages[0]['content'] }}"
    tok.save_pretrained(model / "tokenizer")

    dataset = root / "data"
    dataset.mkdir()
    for i, name in enumerate(("red", "green", "blue")):
        Image.new("RGB", (64, 64 + 16 * i), name).save(dataset / f"{i}.png")
        (dataset / f"{i}.txt").write_text(name, encoding="utf8")

    cfg = root / "run.toml"
    cfg.write_text("""schema_version = 1
[model]
root = "model"
[data]
directory = "data"
resolution = 64
[lora]
rank = 4
alpha = 4
[training]
precision = "fp32"
gradient_accumulation_steps = 2
max_steps = 4
save_every = 2
seed = 42
[runtime]
device = "cpu"
[output]
parent = "runs"
name = "same"
""", encoding="utf8")
    return cfg
