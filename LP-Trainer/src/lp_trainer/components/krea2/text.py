"""Encode only the twelve retained Qwen3-VL states and cache their frozen K2 projection."""

from contextlib import ExitStack

import torch
from torch import nn

from ...files import UserError
from ...models.encoders import _StreamDecoder
from ...models.text_attention import attention_context
from ...models.weights import assign
from .backbone import load_fusion
from .spec import TAPS
from .tokens import PREFIX, checked_ids, from_part

_PREFIX_LENGTH = len(PREFIX)


def _states(model, embedded, *, taps=TAPS, offset=_PREFIX_LENGTH):
    """Tap hidden index n at decoder layer n-1, avoiding the 36-layer output tuple."""
    chunks = []

    def keep(_module, _inputs, output):
        state = output[0] if isinstance(output, tuple) else output
        chunks.append(state[:, offset:])

    with ExitStack() as stack:
        for index in taps:
            stack.enter_context(model.layers[index - 1].register_forward_hook(keep))
        model(inputs_embeds=embedded, use_cache=False, return_dict=True)
    if len(chunks) != len(taps):
        raise UserError("Qwen3-VL 隐藏层数量异常")
    return torch.stack(chunks, dim=2)


def _qwen(part, dtype, device, reserve, emit):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextConfig,
        Qwen3VLTextModel,
        Qwen3VLTextRotaryEmbedding,
    )

    config = Qwen3VLTextConfig(**part["config"])
    with torch.device("meta"):
        model = Qwen3VLTextModel(config)
    model.rotary_emb = Qwen3VLTextRotaryEmbedding(config)
    assign(model, part, "text_encoder", dtype=dtype)
    # The last tapped state is the input of layer 36. Neither it nor the
    # terminal norm, vision tower or vocabulary logits are required.
    del model.layers[TAPS[-1]:]
    model.norm = nn.Identity()
    model.rotary_emb.to(device)
    if device.type == "cuda":
        budget = max(0, torch.cuda.mem_get_info(device)[0] - int(reserve * 2**30))
        paged = 0
        for i, layer in enumerate(model.layers):
            size = sum(v.nbytes for v in layer.state_dict().values())
            if size <= budget:
                layer.to(device)
                budget -= size
            else:
                model.layers[i] = _StreamDecoder(layer, device)
                paged += 1
        emit("text_encoder", layers=len(model.layers), offloaded=paged)
    return model.eval()


class Captions:
    def __init__(self, run, device, pending):
        self.run, self.device = run, device
        self.limit = run.cfg["data"]["max_tokens"]
        self.tok = from_part(run.parts["tokenizer"])
        self.tokens = {}
        self.model = None
        for row in pending:
            if run.stopping():
                return
            self.tokens[row["text"]] = checked_ids(self.tok, row, self.limit)
        maximum = max(map(len, self.tokens.values()), default=len(PREFIX)) - len(PREFIX)
        run.emit("tokens", unique=len(self.tokens), longest=maximum, limit=self.limit)

    def _load(self):
        # Reserve space for text fusion first, then place only the Qwen layers
        # that fit. Its vocabulary stays on CPU. Never construct the vision model.
        parts = self.run.parts
        self.fusion = load_fusion(parts["transformer"], self.device, torch.bfloat16)
        self.model = _qwen(parts["text_encoder"], torch.bfloat16, self.device,
                           self.run.cfg["runtime"]["text_reserve_gib"], self.run.emit)

    def batch_key(self, sample):
        return len(self.tokens[sample["text"]])

    def __call__(self, sample):
        return self.batch([sample])[0]

    @torch.inference_mode()
    def batch(self, samples):
        rows = {}
        for sample in samples:
            key = sample["text"]
            if key not in rows:
                rows[key] = self.tokens.pop(key, None) or checked_ids(self.tok, sample, self.limit)
        # Grouping by exact input length removes padding inside the chat
        # template. Suffix tokens then automatically have the correct RoPE ids.
        tokens = torch.tensor([rows[row["text"]] for row in samples], dtype=torch.long)
        if self.model is None:
            self._load()
        embedded = self.model.embed_tokens(tokens).to(self.device)
        with attention_context(self.device, tokens.size(1)):
            tapped = _states(self.model, embedded)
        features = self.fusion(tapped)
        return features.to(device="cpu", dtype=torch.bfloat16).contiguous().unbind(0)
