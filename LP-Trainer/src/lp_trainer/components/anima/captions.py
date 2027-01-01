"""Freeze and cache Qwen3 + Anima's text conditioner in the text-only worker."""

import torch
from safetensors import safe_open

from ...files import UserError
from ...models.encoders import _StreamDecoder
from ...models.text_attention import attention_context
from ...models.weights import assign
from .assets import canonical
from .tokens import DualTokenizer


def _conditioner(part, device, dtype):
    from diffusers.models.condition_embedders.condition_embedder_anima import (
        AnimaRotaryEmbedding,
        AnimaTextConditioner,
    )

    with torch.device("meta"):
        # Zero context is applied only after the K/V projections inside the
        # backbone. Never write hundreds of padding rows to each cache file.
        model = AnimaTextConditioner(min_sequence_length=0)
    model.rotary_emb = AnimaRotaryEmbedding(64).to(device)
    state = {}
    for filename in part["shards"]:
        with safe_open(filename, framework="pt", device="cpu") as file:
            for raw in file.keys():
                key = canonical("transformer", raw)
                if key.startswith("llm_adapter."):
                    state[key.removeprefix("llm_adapter.")] = file.get_tensor(raw).to(device, dtype)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def _qwen(part, device, dtype, reserve_gib, emit):
    from transformers import Qwen3Config, Qwen3Model
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    config = Qwen3Config(vocab_size=151936, hidden_size=1024, intermediate_size=3072,
                         num_attention_heads=16, num_key_value_heads=8, num_hidden_layers=28,
                         head_dim=128, max_position_embeddings=32768, rope_theta=1_000_000,
                         rms_norm_eps=1e-6, use_cache=False)
    with torch.device("meta"):
        text = Qwen3Model(config)
    text.rotary_emb = Qwen3RotaryEmbedding(config).to(device)
    assign(text, part, "text_encoder", dtype=dtype)
    # Keep the large frozen vocabulary on CPU. Only send the looked-up rows.
    paged = 0
    if device.type == "cuda":
        text.norm.to(device)
        budget = max(0, torch.cuda.mem_get_info(device)[0] - int(reserve_gib * 2**30))
        for i, layer in enumerate(text.layers):
            size = sum(t.nbytes for t in layer.state_dict().values())
            if size <= budget:
                layer.to(device)
                budget -= size
            else:
                text.layers[i] = _StreamDecoder(layer, device)
                paged += 1
    emit("text_encoder", layers=len(text.layers), offloaded=paged)
    return text.eval().requires_grad_(False)


class Captions:
    def __init__(self, parts, cfg, device, emit):
        self.device, self.parts, self.cfg, self.emit = device, parts, cfg, emit
        self.dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.tokenize = DualTokenizer(parts["tokenizer"], cfg["data"]["max_tokens"])
        self.pending = {}
        self.model = self.conditioner = None

    def preflight(self, samples, stopping):
        longest = 0
        for row in samples:
            if stopping():
                return
            source, target = self.tokenize(row["prompt"])
            if (len(target) != row.get("text_tokens", len(target))
                    or len(source) != row.get("source_tokens", len(source))):
                raise UserError("Anima 双分词器与预检长度不一致，请重新预检")
            self.pending[row["text"]] = (source, target)
            longest = max(longest, len(source), len(target))
        self.emit("tokens", unique=len(self.pending), longest=longest, limit=self.tokenize.limit)

    def batch_key(self, sample):
        source, target = self.pending[sample["text"]]
        return len(source), len(target)

    def __call__(self, row):
        return self.batch([row])[0]

    @torch.inference_mode()
    def batch(self, samples):
        if self.conditioner is None:
            self.conditioner = _conditioner(self.parts["transformer"], self.device, self.dtype)
        pairs = [self.pending[s["text"]] for s in samples]
        for row in samples:
            self.pending.pop(row["text"], None)
        source, target = zip(*pairs, strict=True)
        # Each chunk has a fixed shape for both encoders, even after partial
        # cache hits. Empty prompts still have a learned T5 EOS embedding.
        mask = None
        if not source[0]:
            shape = (len(pairs), 1)
            context = torch.zeros((*shape, 1024), dtype=self.dtype, device=self.device)
            mask = torch.zeros(shape, dtype=torch.bool, device=self.device)
        else:
            if self.model is None:
                reserve = self.cfg["runtime"]["text_reserve_gib"]
                self.model = _qwen(self.parts["text_encoder"], self.device, self.dtype, reserve, self.emit)
            embeds = self.model.embed_tokens(torch.tensor(source, dtype=torch.long)).to(self.device)
            with attention_context(self.device, embeds.size(1)):
                context = self.model(inputs_embeds=embeds, use_cache=False, return_dict=True).last_hidden_state
        ids = torch.tensor(target, dtype=torch.long, device=self.device)
        result = self.conditioner(context, ids, source_attention_mask=mask)
        return result.to(device="cpu", dtype=torch.bfloat16).contiguous().unbind(0)
