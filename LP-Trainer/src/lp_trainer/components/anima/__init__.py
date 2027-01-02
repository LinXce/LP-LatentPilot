"""CircleStone Anima Base. Only the training and cache hooks import torch."""

import math
from dataclasses import replace
from importlib.metadata import version

from ...data.tokens import valid_token_count
from ...files import UserError
from ...models import grouped
from ...models.nvfp4_headers import note_layout, packed_bytes, table_bytes
from ...models.projection_storage import COMPRESSED_STORAGE, DENSE_STORAGE, nf4_bytes
from ...models.qwen_vae_spec import cache_key
from ..base import BaseModel, CacheKeys, Field, Requirement
from ..flow import flow_fields, flow_support
from ..memory import estimate_flow
from ..projection_policy import ProjectionPolicy
from . import assets
from .spec import BASE, QWEN_DEPTH, TARGETS, dit_shapes, path, projections, stage_conditioning
from .tokens import CONTEXT_FLOOR, lengths

_POLICY = ProjectionPolicy(BASE.depth, TARGETS, projections(), path)
_LORA = (
    ("rank", Field(32, "Anima 的 LoRA 秩，建议从 32 开始", (), 1, 256)),
    ("alpha", Field(32., "LoRA 缩放分子，实际比例为 alpha / rank", (), 1e-6, 4096)),
)
_INT8 = Requirement("runtime.compute_mode", "fast_int8", "runtime.base_storage", "int8",
                    "Anima 的 INT8 加速需要将底模存储设为 INT8")


class Anima(BaseModel):
    requires_token_lengths = True
    # The final gated MLP dominates the observed text-condition error.
    preserve_text_weights = frozenset(f"layers.{QWEN_DEPTH-1}.mlp.{name}_proj.weight"
                                      for name in ("up", "gate", "down"))
    support = tuple(replace(s, option_overrides=_LORA if s.adapter == "lora" else (),
                            requirements=s.requirements + (_INT8,)) for s in flow_support())

    def fields(self):
        return flow_fields(BASE.depth) | {
            "model.transformer": Field("", "Anima Base 单文件，含冻结的 LLM adapter", path=True),
            "model.text_encoder": Field("", "Qwen3-0.6B Base 文本编码器权重", path=True),
            "model.tokenizer": Field("", "含 Qwen3 与 T5 两套分词器的父目录", path=True),
            "model.vae": Field("", "Qwen-Image VAE，16 通道，非 2.1 版", path=True),
            "data.max_tokens": Field(0, "Qwen3 和 T5 分别检查上限，T5 含结束符。0 不限，超限报错。"
                                      "批次预算的 512 行下限不参与上限检查。", minimum=0),
            "training.learning_rate": Field(2e-5, "Anima 每次更新的学习率。Prodigy 使用学习率倍率，未指定时为 1", (), 1e-12, 1.0),
            "sample.steps": Field(35, "Euler 去噪步数", (), 1, 200),
            "sample.guidance": Field(4., "CFG 引导，1 关闭负向分支", (), 1, 30),
            "sample.shift": Field(3., "Anima 采样时间偏移", (), 0.1, 50),
        }

    def validate_config(self, cfg, explicit):
        _POLICY.validate(cfg)
        if cfg["training"]["loss"] != "huber" and "training.huber_delta" in explicit:
            raise UserError("huber_delta 仅在 Huber 损失下生效")

    def projection_fields(self):
        return _POLICY.fields()

    def projection_schema(self):
        return _POLICY.describe()

    def reference_shapes(self, transformer=None):
        return _POLICY.layout({"targets": "all"}, 0.)

    def storage_projection(self, raw):
        from .assets import storage_projection

        return storage_projection(raw)

    def storage_targets(self, raw):
        from .assets import canonical

        return (canonical("transformer", raw).removesuffix(".weight"),)

    def inspect_transformer(self, paths):
        from ...models.asset_sets import inspect_part

        return inspect_part("transformer", paths, assets.inspect)

    def inspect_text_encoder(self, paths):
        from ...models.asset_sets import inspect_part

        return inspect_part("text_encoder", paths, assets.inspect)

    def targets(self, cfg, parts, options):
        if cfg["runtime"].get("compute_mode") == "fast_int8":
            # The workflow's storage switch covers floating matrices only.
            # Do not pass pre-encoded FP8 bytes to an INT8 GPU kernel.
            packed = parts.get("transformer", {}).get("quantization", {})
            if any(layout["format"] != "int8_tensorwise" for layout in packed.values()):
                raise UserError("Anima 的 INT8 加速不能用于已量化的 FP8 或 NVFP4 投影，请改用 BF16 加速")
        return _POLICY.layout(options, cfg["training"]["learning_rate"])

    def export_prefix(self, path):
        return "lora_unet_" + path.replace(".", "_")

    def plan(self, model, *, transformer_only=False):
        from ...models.asset_sets import plan_assets

        return plan_assets(model, assets.REPO, weights=assets.WEIGHTS, tokenizers=assets.TOKENIZERS,
                           transformer_only=transformer_only)

    def resolve(self, model, *, full, acquire=False, emit=None, plan=None):
        from ...models.asset_sets import resolve_assets

        if plan is not None and plan.repo != assets.REPO:
            raise UserError("模型安装计划不属于 Anima")
        return resolve_assets(plan or self.plan(model), full=full, acquire=acquire, emit=emit,
                              inspect=assets.inspect)

    def pipeline_placement(self, cfg, part, plan, free, host, initial, *, card=None):
        from ..pipeline_plan import select
        from ..projection_policy import first_adapted
        from .memory import _cache_plan

        first = first_adapted(cfg[cfg["components"]["adapter"]])
        return select(cfg, plan, free, host, initial, 13 * BASE.width * 4,
                      lambda used: _cache_plan(plan, cfg, BASE.depth - first, free - used)[-1], part=part)

    def estimate(self, cfg, parts, samples, trainable, tokens, *, optimizer_bytes=None):
        # Only the ten targetable projections per block are packed or paged.
        # Both text networks live exclusively in the caption worker.
        size = 2 if cfg["training"]["precision"] == "bf16" else 4
        projected = sum(src * dst for src, dst in projections().values())
        shapes = dit_shapes()
        fixed = (sum(math.prod(s) for s in shapes.values()) - BASE.depth * projected) * size
        parked = 0
        if cfg["runtime"].get("low_vram"):
            parked = sum(math.prod(s) for key, s in shapes.items() if stage_conditioning(key)) * size
        packed = {assets.canonical("transformer", key): entry
                  for key, entry in parts.get("transformer", {}).get("quantization", {}).items()}
        storage = cfg["runtime"]["base_storage"]
        # Count frozen projection rows individually for partially quantized sources.
        # Per-row FP32 scales are a conservative upper bound for scalar scales.
        layout = projections()
        fp4 = sum(packed.get(path(i, name) + ".weight", {}).get("format", storage) == "nvfp4"
                  for i in range(BASE.depth) for name in layout)
        fixed += table_bytes(fp4, cfg["runtime"])

        def matrix_bytes(key, src, dst):
            entry = packed.get(key, {})
            if entry.get("format") in grouped.BITS:
                return grouped.weight_bytes(entry)
            if entry.get("format", storage) == "nf4":
                return nf4_bytes(dst, src)
            if entry.get("format", storage) == "nvfp4":
                return packed_bytes(dst, src)
            if storage in COMPRESSED_STORAGE or key in packed:
                return src * dst + 4 * dst
            return src * dst * (2 if storage in DENSE_STORAGE else size)

        layers = [sum(matrix_bytes(path(i, name) + ".weight", src, dst) for name, (src, dst) in layout.items())
                  for i in range(BASE.depth)]
        plan = estimate_flow(cfg, samples, trainable, max(tokens or 0, CONTEXT_FLOOR), self.stride,
                             BASE.width, BASE.depth, layers, fixed - parked,
                             scratch=BASE.width**2 * 4 * (4 + size), optimizer_bytes=optimizer_bytes,
                             eager_per_row=36 * BASE.width * size, policy=_POLICY)
        note_layout(plan, fp4, BASE.depth * len(layout), cfg["runtime"])
        if parked:
            plan["conditioning_host_bytes"] = parked
        return plan

    def measure_tokens(self, cfg, parts, samples, *, bind=False, check=None, conditions=None):
        return lengths(parts["tokenizer"], cfg, samples, bind=bind, check=check, stride=self.stride,
                       conditions=conditions)

    def preview_prompts(self, sample):
        prompts = super().preview_prompts(sample)
        if prompts and sample["guidance"] > 1:
            prompts["negative"] = sample["negative_prompt"]
        return prompts

    def cache_keys(self, cfg, parts):
        rt = cfg["runtime"]
        return CacheKeys(
            latents=cache_key(cfg, parts),
            text=("anima-conditioned-v1", rt["device"], version("torch"), version("transformers"),
                  version("diffusers"), version("tokenizers"), parts["text_encoder"]["digest"],
                  parts["tokenizer"]["digest"], parts["transformer"]["digest"],
                  cfg["data"]["max_tokens"], rt.get("text_encoder_batch_size", 1)),
            mask=("alpha-v1", version("pillow")),
        )

    def cache_dtype(self, kind):
        return "BF16" if kind == "text" else "F32"

    def valid_shape(self, cfg, parts, sample, kind, shape):
        if kind in ("latents", "mask"):
            w, h = sample["bucket"]
            channels = BASE.channels if kind == "latents" else 1
            return tuple(shape) == (channels, h // self.stride, w // self.stride)
        limit = cfg["data"]["max_tokens"]
        source = sample.get("source_tokens", 0)
        return (kind == "text" and len(shape) == 2 and shape[1] == BASE.text
                and type(source) is int and source >= 0 and valid_token_count(max(1, source), limit)
                and valid_token_count(shape[0], limit)
                and shape[0] == sample.get("text_tokens", shape[0]))

    def encoder(self, kind, run, device, pending):
        from ...models.qwen_vae import Images
        from .captions import Captions

        if kind == "latents":
            return Images(run.parts, run.cfg, device, run.emit)
        encoder = Captions(run.parts, run.cfg, device, run.emit)
        encoder.preflight(pending, run.stopping)
        return encoder

    def build(self, run, device):
        from .training import AnimaSession

        return AnimaSession(run, device)


MODELS = (Anima("anima", "Anima Base", "anima", "base", 16),)
