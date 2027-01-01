"""Single-shape CUDA replay for repeated unpadded MOSS text cache misses."""

from collections import Counter
from time import perf_counter

import torch

from ..components.memory import device_space

# Keep only one graph. No capture for long or heterogeneous workloads with
# little reuse. Batch slots, token IDs and the storage precision never change.
_WARM = 2
_CHECKS = 2
_MAX_LENGTH = 192


def candidate(tokens, runtime):
    if (runtime.get("device") != "cuda" or runtime.get("kernel_mode") == "legacy"
            or runtime.get("compute_mode") not in ("fast_bf16", "fast_int8")
            or runtime.get("low_vram") or runtime.get("text_encoder_batch_size", 1) != 1
            or runtime.get("adaptive_cache_policy") == "memory" or len(tokens) < 16):
        return
    counts = Counter(t.size(-1) for t in tokens.values())
    if max(counts) > _MAX_LENGTH:
        return
    length, n = counts.most_common(1)[0]
    if n >= (16 if length <= 96 else 24) and length >= 2:
        return length, n


def faster(eager, replays, setup, remaining):
    """Amortize the actual capture plus both correctness checks, conservatively."""
    saving = min(eager) - max(replays)
    return saving > min(eager) * .05 and saving * remaining > setup + sum(replays)


def prepare(model, shape, device, runtime, emit):
    if not shape or torch.version.hip or getattr(model.config, "_attn_implementation", None) != "sdpa":
        return
    if (model.training or torch.cuda.is_current_stream_capturing() or
            any(not t.is_cuda for t in model.layers.buffers()) or
            any(not t.is_cuda for t in model.layers.parameters())):
        return
    try:
        _, free = device_space(device, runtime)
        if free >= 1536 * 2**20:
            return Replay(model, shape, device, emit)
    except (RuntimeError, OSError) as exc:
        emit("text_graph", enabled=False, tokens=shape[0], message=f"无法准备重放（{type(exc).__name__}）")


class Replay:
    """One encoder owns the static buffers. The caller copies each output to CPU."""

    def __init__(self, model, shape, device, emit):
        self.model, self.emit = model, emit
        self.length, self.total = shape
        self.stream = torch.cuda.Stream(device=device)
        self.eager, self.replays = [], []
        self.ready = self.disabled = False
        self.graph = self.src = self.dst = None
        self.uses = 0

    def _release(self):
        self.disabled = True
        self.graph = self.src = self.dst = None

    def _drop(self, reason):
        self._release()
        self.emit("text_graph", enabled=False, tokens=self.length, message=f"保留普通文本编码 · {reason}")

    def _capture(self, x):
        start = perf_counter()
        self.src = x.clone()
        self.graph = torch.cuda.CUDAGraph()
        # Tracing can turn an implicit causal mask into an explicit matrix,
        # expanding KV heads and changing SDPA's algorithm. Equal-length,
        # unpadded prefill uses native causal SDPA, exactly as in eager mode.
        masks = {"full_attention": None, "linear_attention": None}
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.dst = self.model(inputs_embeds=self.src, attention_mask=masks, use_cache=False,
                                  return_dict=True).last_hidden_state
        self.setup = perf_counter() - start

    def _run(self, x):
        self.src.copy_(x)
        self.graph.replay()

    def forward(self, x):
        if self.ready and self.uses >= self.total - len(self.eager):
            # The caller consumed the final replay on CPU. Free its private
            # pool before processing any further, different-length captions.
            self._release()
        if (self.disabled or x.shape[:2] != (1, self.length) or x.dtype != torch.bfloat16
                or x.device != self.stream.device or not x.is_contiguous() or not torch.is_inference_mode_enabled()):
            return None
        if self.ready:
            try:
                self._run(x)
            except RuntimeError as exc:
                self._drop(f"重放不可用（{type(exc).__name__}）")
                return None
            self.uses += 1
            return self.dst

        # Warm up with actual requested captions on the capture stream.
        # Until both checks pass, always give the caller the eager value.
        self.stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(self.stream):
            start = perf_counter()
            expected = self.model(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state
            self.stream.synchronize()
            self.eager.append(perf_counter() - start)
            if len(self.eager) <= _WARM:
                return expected
            try:
                if self.graph is None:
                    self._capture(x)
                start = perf_counter()
                self._run(x)
                self.stream.synchronize()
                self.replays.append(perf_counter() - start)
                matched = torch.equal(self.dst.view(torch.int16), expected.view(torch.int16))
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
                self._drop(f"捕获不可用（{type(exc).__name__}）")
                return expected
        if not matched:
            self._drop("重放与原输出不同")
        elif len(self.replays) == _CHECKS:
            remaining = self.total - len(self.eager)
            if faster(self.eager[_WARM:], self.replays, self.setup, remaining):
                self.ready = True
                self.emit("text_graph", enabled=True, tokens=self.length, remaining=remaining,
                          message=f"已逐位核对两次，后续 {remaining} 条同长度文本可复用 CUDA 图（{self.length} Token）")
            else:
                self._drop("剩余文本的预计收益不足")
        return expected
