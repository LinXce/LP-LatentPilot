"""Krea 2 image-training component. Imported by catalog generation without PyTorch."""

from dataclasses import replace
from importlib.metadata import version

from ...data.tokens import valid_token_count
from ...files import UserError
from ..base import BaseModel, CacheKeys, Field
from ..flow import flow_fields, flow_support
from ..projection_policy import ProjectionPolicy
from .spec import DEPTH, PATCH_CHANNELS, TARGETS, WIDTH, dimensions, projection, validate_fast_int8
from .tokens import PREFIX, SUFFIX, from_part, ids

POLICY = ProjectionPolicy(DEPTH, TARGETS, dimensions(), projection)


class Krea2(BaseModel):
    support = flow_support()

    def reference_shapes(self, transformer=None):
        return POLICY.layout({"targets": "all"}, 0.)

    def storage_projection(self, raw):
        from .assets import storage_projection

        return storage_projection(raw)

    def storage_targets(self, raw):
        from .spec import dit_key

        return (dit_key(raw).removesuffix(".weight"),)

    def inspect_transformer(self, paths):
        from ...models.asset_sets import inspect_part
        from .assets import inspect

        return inspect_part("transformer", paths, inspect)

    def inspect_text_encoder(self, paths):
        from ...models.asset_sets import inspect_part
        from .assets import inspect

        return inspect_part("text_encoder", paths, inspect)

    def comfy_projection(self, path):
        from .spec import original_projection

        return original_projection(path)

    def fields(self):
        options = flow_fields(DEPTH)
        # Preserve floating point unless the user explicitly opts into compression.
        for name, value in (("training.time_shift", 2.5), ("runtime.auto_offload", True),
                            ("runtime.train_reserve_gib", 5.5), ("sample.steps", 28)):
            options[name] = replace(options[name], default=value)
        return options | {
            "model.transformer": Field("", "Krea 2 主模型，推荐训练用 RAW，可选目录或 safetensors 文件", path=True),
            "model.text_encoder": Field("", "Qwen3-VL-4B-Instruct 目录或权重文件", path=True),
            "model.tokenizer": Field("", "Qwen3-VL 分词器目录或 tokenizer.json 文件", path=True),
            "model.vae": Field("", "16 通道 Qwen-Image VAE 目录或文件", path=True),
            "data.max_tokens": Field(0, "实际进入 Krea 2 的文本 Token 数，含 5 个后缀，0 不限，超限不截断",
                                     minimum=0),
            "sample.guidance": Field(5.5, "LP 的 CFG 系数比 Krea 原生参数大 1，5.5 对应 RAW 的 4.5，1 关闭负向分支",
                                     (), 1, 30),
            "sample.shift": Field(0., "0 按图像尺寸计算 Krea 2 RAW 采样偏移，正值指定偏移倍率", (), 0, 50),
        }

    def projection_fields(self):
        return POLICY.fields()

    def projection_schema(self):
        return POLICY.describe()

    def validate_config(self, cfg, explicit):
        POLICY.validate(cfg)
        if cfg["training"]["loss"] != "huber" and "training.huber_delta" in explicit:
            raise UserError("huber_delta 仅在 Huber 损失下生效")
        if 0 < cfg["data"]["max_tokens"] < len(SUFFIX):
            raise UserError("Krea 2 模板后缀占用 5 个 Token，请把 data.max_tokens 设为 0 或至少 5")

    def plan(self, model, *, transformer_only=False):
        from ...models.asset_sets import plan_assets
        from .assets import REPO, TOKENIZERS, WEIGHTS

        return plan_assets(model, REPO, weights=WEIGHTS, tokenizers=TOKENIZERS,
                           split_tokenizer=("qwen25_tokenizer",), transformer_only=transformer_only)

    def resolve(self, model, *, full, acquire=False, emit=None, plan=None):
        from ...models.asset_sets import resolve_assets
        from .assets import REPO, inspect

        plan = plan or self.plan(model)
        if plan.repo != REPO:
            raise UserError("模型安装计划不属于 Krea 2")
        return resolve_assets(plan, full=full, acquire=acquire, emit=emit, inspect=inspect)

    def targets(self, cfg, parts, options):
        runtime = cfg["runtime"]
        if runtime.get("compute_mode") == "fast_int8":
            validate_fast_int8(parts["transformer"], runtime["base_storage"])
        return POLICY.layout(options, cfg["training"]["learning_rate"])

    def pipeline_placement(self, cfg, part, plan, free, host, initial, *, card=None):
        from ..pipeline_plan import select
        from ..projection_policy import first_adapted
        from .memory import prefetch_scales, retention

        first = first_adapted(cfg[cfg["components"]["adapter"]])
        return select(cfg, plan, free, host, initial, prefetch_scales(),
                      lambda used: retention(plan, cfg, first, free - used)[1], part=part)

    def estimate(self, cfg, parts, samples, trainable, tokens, *, optimizer_bytes=None):
        from .memory import estimate

        return estimate(cfg, parts["transformer"], samples, trainable, tokens, self.stride,
                        optimizer_bytes=optimizer_bytes)

    def measure_tokens(self, cfg, parts, samples, *, bind=False, check=None, conditions=None):
        from ...models.token_plan import measure

        tok = from_part(parts["tokenizer"])
        report = measure(parts["tokenizer"], cfg, samples, bind=bind, check=check, stride=self.stride,
                         encode=lambda text: len(ids(tok, text)) - len(PREFIX), conditions=conditions)
        report["template_suffix"] = len(SUFFIX)
        return report

    def preview_prompts(self, sample):
        prompts = super().preview_prompts(sample)
        if prompts and sample["guidance"] > 1:
            prompts["negative"] = sample["negative_prompt"]
        return prompts

    def cache_keys(self, cfg, parts):
        from ...models.qwen_vae_spec import cache_key

        runtime = cfg["runtime"]
        # Text fusion is frozen but is part of the diffusion checkpoint, so
        # sharing text caches solely by Qwen digest would be incorrect.
        return CacheKeys(
            latents=cache_key(cfg, parts),
            text=("k2-fused-v1", parts["transformer"]["digest"], parts["text_encoder"]["digest"],
                  parts["tokenizer"]["digest"], runtime["device"], runtime["text_encoder_batch_size"],
                  version("torch"), version("transformers"), version("diffusers")),
            mask=("alpha-v1", version("pillow")),
        )

    def cache_dtype(self, kind):
        return "BF16" if kind == "text" else "F32"

    def valid_shape(self, cfg, parts, sample, kind, shape):
        if kind in ("latents", "mask"):
            w, h = sample["bucket"]
            return list(shape) == [PATCH_CHANNELS if kind == "latents" else 1, h // self.stride, w // self.stride]
        return (kind == "text" and len(shape) == 2 and shape[1] == WIDTH and shape[0] >= len(SUFFIX)
                and valid_token_count(shape[0], cfg["data"]["max_tokens"])
                and shape[0] == sample.get("text_tokens", shape[0]))

    def encoder(self, kind, run, device, pending):
        if kind == "latents":
            from ...models.qwen_vae import Images

            return Images(run.parts, run.cfg, device, run.emit)
        from .text import Captions

        return Captions(run, device, pending)

    def build(self, run, device):
        from .training import KreaSession

        return KreaSession(run, device)


MODELS = (Krea2("krea2", "Krea 2", "krea2", "k2", 16),)
