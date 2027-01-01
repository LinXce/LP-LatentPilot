"""Offline encoders, constructed from explicit model classes and safetensors."""

import shutil
import tempfile
from itertools import chain
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..components.memory import device_space
from ..data.pixels import read_pixels
from ..data.tokens import valid_token_count
from ..files import UserError
from .text_attention import attention_context
from .weights import assign, stream_text_projections


class Images:
    def __init__(self, parts, cfg, device, emit):
        from diffusers import AutoencoderKLFlux2

        self.device = device
        self.tiling = cfg["runtime"]["vae_tiling"]
        part = parts["vae"]
        args = {k: v for k, v in part["config"].items() if not k.startswith("_")}
        with torch.device("meta"):
            vae = AutoencoderKLFlux2(**args)
        # Keep the unused half file-backed. A cache worker only encodes,
        # while a preview in the training process only decodes.
        self.vae = assign(vae, part, "vae")
        self.vae.bn.to(device=device, dtype=torch.float32)
        self._active = set()
        if self.tiling:
            self.vae.enable_tiling()
            self.vae.tile_sample_min_size = min(self.vae.tile_sample_min_size, 512)
            self.vae.tile_latent_min_size = self.vae.tile_sample_min_size // 8
        self.mean = self.vae.bn.running_mean.view(1, -1, 1, 1)
        self.std = (self.vae.bn.running_var + args.get("batch_norm_eps", 1e-4)).sqrt().view(1, -1, 1, 1)

    def _activate(self, name, projection):
        if name in self._active:
            return
        getattr(self.vae, name).to(device=self.device, dtype=torch.float32)
        conv = getattr(self.vae, projection)
        if conv is not None:
            conv.to(device=self.device, dtype=torch.float32)
        self._active.add(name)

    def __call__(self, sample):
        return self.batch([sample])[0]

    @staticmethod
    def batch_key(sample):
        return tuple(sample["bucket"])

    @torch.inference_mode()
    def batch(self, samples):
        self._activate("encoder", "quant_conv")
        pixels = {}
        for sample in samples:
            if id(sample) not in pixels:
                pixels[id(sample)] = read_pixels(sample)
        tensors = [pixels[id(sample)] for sample in samples]
        x = (tensors[0] if len(tensors) == 1 else torch.cat(tensors)).to(self.device)
        # Flux2 mode is deterministic. Pixel-unshuffle retains the (C, dy, dx) order.
        z = self.vae.encode(x).latent_dist.mode()
        latent = (F.pixel_unshuffle(z, 2) - self.mean) / self.std
        return latent.float().contiguous().cpu().unbind(0)


    @torch.inference_mode()
    def decode(self, latent):
        self._activate("decoder", "post_quant_conv")
        z = latent.to(device=self.device, dtype=torch.float32) * self.std + self.mean
        pixels = self.vae.decode(F.pixel_shuffle(z, 2), return_dict=False)[0]
        if not torch.isfinite(pixels).all():
            raise UserError("采样解码结果含非有限值")
        return pixels[0].clamp_(-1, 1).add_(1).mul_(127.5).round_().byte().permute(1, 2, 0).cpu()


class _StreamDecoder(nn.Module):
    """Retain one file-backed CPU copy and transfer one decoder layer per call."""

    def __init__(self, layer, device, *, compact=False):
        super().__init__()
        self.layer = layer
        self.device = device
        self.streamed = stream_text_projections(layer) if compact else ()

    def forward(self, *args, **kwargs):
        items = chain(self.layer.named_parameters(), self.layer.named_buffers())
        weights = {name: v if name.rpartition(".")[0] in self.streamed else v.to(self.device)
                   for name, v in items}
        return torch.func.functional_call(self.layer, weights, args, kwargs, strict=True)


def place_text_layers(layers, device, runtime, emit):
    """Share the CUDA residency policy across all three Qwen text workers."""
    paged = 0
    if device.type == "cuda":
        low = runtime.get("low_vram", False)
        budget = 0
        if not low:
            _, free = device_space(device, runtime)
            budget = max(0, free - int(runtime["text_reserve_gib"] * 2**30))
        for i, layer in enumerate(layers):
            size = sum(t.nbytes for t in layer.state_dict().values())
            if not low and size <= budget:
                layer.to(device)
                budget -= size
            else:
                layers[i] = _StreamDecoder(layer, device, compact=low)
                paged += 1
    emit("text_encoder", layers=len(layers), offloaded=paged)
    if device.type == "cuda" and isinstance(layers, nn.Module):
        from . import int8_weight, w4_decode

        w4_decode.enable(layers, device, runtime, emit, scope="text_encoder")
        int8_weight.enable(layers, device, runtime, emit, scope="text_encoder")
        if (runtime.get("compute_mode") in ("fast_bf16", "fast_int8") and runtime.get("kernel_mode") != "legacy"
                and runtime.get("fp8_decode") != "legacy"):
            from . import fp8_decode

            fp8_decode.enable(layers, device, emit, text=True)


def _tokenizer(part):
    from transformers import Qwen2Tokenizer

    # Keep unrelated files in the original directory out of the tokenizer.
    # Exactly the files bound by the run participate in cache identity.
    with tempfile.TemporaryDirectory(prefix="lp-tokenizer-") as folder:
        for item in part["files"]:
            shutil.copyfile(item["path"], Path(folder) / Path(item["path"]).name)
        return Qwen2Tokenizer.from_pretrained(folder, local_files_only=True)


class Captions:
    def __init__(self, parts, cfg, device, emit):
        self.device = device
        self.limit = cfg["data"]["max_tokens"]
        self.tok = _tokenizer(parts["tokenizer"])
        self.part, self.cfg, self.emit = parts["text_encoder"], cfg, emit
        self.tokens = {}
        self.model = None
        self.replay = self.graph_shape = None

    def _load(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5TextConfig,
            Qwen3_5TextModel,
            Qwen3_5TextRotaryEmbedding,
        )

        device, part, cfg = self.device, self.part, self.cfg
        args = part["config"].get("text_config", part["config"])
        config = Qwen3_5TextConfig(**args)
        if not self.tok.chat_template or len(self.tok) > config.vocab_size:
            raise UserError("本地 tokenizer 与文本编码器不匹配或缺少聊天模板")
        with torch.device("meta"):
            text = Qwen3_5TextModel(config)
        # These frequency buffers are derived from config, not serialized weights.
        text.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.model = assign(text, part, "text_encoder", dtype=dtype)
        if device.type == "cuda":
            text.norm.to(device)
            text.rotary_emb.to(device)
            place_text_layers(text.layers, device, cfg["runtime"], self.emit)
        self.model.eval()
        if self.graph_shape:
            from .text_graph import prepare

            self.replay = prepare(self.model, self.graph_shape, device, cfg["runtime"], self.emit)

    def preflight(self, samples, stopping):
        # Validate even the final caption before allocating the 9B encoder.
        maximum = 0
        for sample in samples:
            if stopping():
                return
            if sample["text"] not in self.tokens:
                ids = self._tokenize(sample)
                self.tokens[sample["text"]] = ids
                maximum = max(maximum, ids.shape[-1])
        if self.model is None and self.device.type == "cuda":
            from .text_graph import candidate

            self.graph_shape = candidate(self.tokens, self.cfg["runtime"])
        self.emit("tokens", unique=len(self.tokens), longest=maximum, limit=self.limit)

    def _tokenize(self, sample):
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": sample["prompt"]}],
            tokenize=False, enable_thinking=True, add_generation_prompt=True,
        )
        ids = self.tok(prompt, return_tensors="pt", truncation=False).input_ids
        length = ids.shape[-1]
        if not valid_token_count(length, self.limit):
            label = sample["caption"] or sample["image"]
            if not length:
                raise UserError(f"{label} 分词结果为空，请检查提示词和分词器")
            raise UserError(f"{label} 含模板共 {length} 个 token，超出 data.max_tokens={self.limit}。"
                            "可以调大该值或设为 0 取消限制")
        if "text_tokens" in sample and length != sample["text_tokens"]:
            raise UserError("model.tokenizer 实际编码长度与训练批次预检不符，请重新检查分词器或停用动态批次")
        return ids

    def batch_key(self, sample):
        return self.tokens[sample["text"]].shape[-1]

    def __call__(self, sample):
        return self.batch([sample])[0]

    @torch.inference_mode()
    def batch(self, samples):
        unique = {}
        for sample in samples:
            key = sample["text"]
            if key not in unique:
                value = self.tokens.pop(key, None)
                unique[key] = self._tokenize(sample) if value is None else value
        ids = [unique[s["text"]] for s in samples]
        ids = ids[0] if len(ids) == 1 else torch.cat(ids)
        if self.model is None:
            self._load()
        # Embedding the small token list on CPU avoids keeping the vocabulary in VRAM.
        embedded = self.model.embed_tokens(ids).to(self.device)
        hidden = self.replay.forward(embedded) if self.replay else None
        if hidden is None:
            with attention_context(self.device, ids.shape[-1]) as grouped:
                hidden = self.model(inputs_embeds=embedded, use_cache=False, return_dict=True).last_hidden_state
            if grouped is not None and grouped.calls:
                self.emit("text_attention", tokens=ids.shape[-1], grouped_layers=grouped.calls)
        return hidden.to(device="cpu", dtype=torch.bfloat16).contiguous().unbind(0)
