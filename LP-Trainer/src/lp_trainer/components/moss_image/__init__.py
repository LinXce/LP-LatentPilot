"""MOSS-Image Base and SFT share an implementation, but pin distinct assets."""

from dataclasses import replace
from importlib.metadata import version

from ...data.encoding_plan import vae_device
from ...data.tokens import token_limit_key, valid_token_count
from ...files import UserError
from ..base import BaseModel, CacheKeys
from ..flow import flow_support
from . import settings
from .policy import resolve_layout


class MossImage(BaseModel):
    support = tuple(replace(s, schedules=settings.MOSS_SCHEDULES) for s in flow_support())
    shared_modulation = True

    def storage_projection(self, raw):
        from ...models.inputs import storage_projection

        return storage_projection(raw)

    def storage_targets(self, raw):
        from ...models.inputs import canonical_key

        path = canonical_key("transformer", raw).removesuffix(".weight")
        if path.endswith(".proj.qkv"):
            return tuple(path[:-3] + key for key in "qkv")
        return (path,)

    def inspect_transformer(self, paths):
        from ...models.inputs import inspect_part

        return inspect_part("transformer", paths)

    def inspect_text_encoder(self, paths):
        from ...models.inputs import inspect_part

        return inspect_part("text_encoder", paths)

    def reference_shapes(self, transformer=None):
        policy = settings.moss_policy(transformer) if transformer is not None else settings.POLICY
        reference = policy.layout({"targets": "all"}, 0.)
        width = policy.sizes["q"][0]
        reference["shared_block_modulation"] = width, width * 6
        return reference

    def projection_schema(self):
        result = settings.POLICY.describe()
        dim = settings.POLICY.sizes["q"][0]
        return {**result, "modulation": [dim, dim * 6]}

    def infer_variant(self, model, base):
        from ...models.discovery import infer_variant

        paths = {key: str((base / value).resolve()) for key in ("root", "transformer")
                 if isinstance(value := model.get(key), str) and value.strip() and "\0" not in value}
        return infer_variant(paths)

    def fields(self):
        return settings.FIELDS.copy()

    def adapter_runtime_fields(self, adapter):
        if adapter == "lora" and self.id == "moss_image_base":
            return {**settings.LORA_RUNTIME, **settings.BASE_LORA_RUNTIME}
        if adapter == "lokr":
            return settings.LOKR_RUNTIME
        return settings.LORA_RUNTIME if adapter == "lora" else {}

    def validate_config(self, cfg, explicit):
        settings.validate(cfg, explicit)

    def projection_fields(self):
        return settings.PROJECTION_FIELDS.copy()

    def plan(self, model, *, transformer_only=False):
        from ...models.discovery import plan_models

        return plan_models(model, self.variant, transformer_only=transformer_only)

    def resolve(self, model, *, full, acquire=False, emit=None, plan=None):
        from ...models.discovery import CATALOG
        from ...models.inputs import describe

        if plan is not None and plan.repo != CATALOG[self.variant]:
            raise UserError(f"模型安装计划不属于当前底模 {self.id}")
        return describe(model, full=full, variant=self.variant, acquire=acquire, emit=emit, plan=plan)

    def targets(self, cfg, parts, options):
        dit = parts["transformer"]["config"]
        if cfg["runtime"]["offload_blocks"] > dit["num_layers"]:
            raise UserError("runtime.offload_blocks 不能超过 DiT 层数")
        if cfg["runtime"].get("compute_mode") == "fast_int8":
            from .memory import validate_int8

            validate_int8(parts["transformer"], cfg["runtime"]["base_storage"])
            if cfg["runtime"].get("moss_int8_split"):
                from ...models.moss_layout import SPLIT_SHAPE

                if (dit["num_layers"], dit["dim"], dit["ffn_dim"]) != SPLIT_SHAPE:
                    raise UserError("高值通道分离仅支持 42 层、宽度 3072 的 MOSS-Image Base 标准结构")
                if any(spec.get("rotation") for spec in parts["transformer"].get("quantization", {}).values()):
                    raise UserError("ConvRot 旋转后的通道位置已改变，请关闭高值通道分离或使用未旋转的底模")
        return resolve_layout(dit, options, cfg.get("training", {}).get("learning_rate", 1e-4))

    def pipeline_placement(self, cfg, part, plan, free, host, initial, *, card=None):
        from ...kernels.hardware import moss_query_rows, tuned_moss
        from ...kernels.registry import allows
        from ..pipeline_plan import select
        from .memory import cache_plan, prefetch_scales
        from .policy import first_adapted

        dit = part["config"]
        runtime = cfg["runtime"]
        # Preflight has no CUDA context. Reserve the padded view whenever
        # aligned cuDNN is possible. The worker uses its actual SDPA selection.
        if (card and tuned_moss(card.get("capability")) and allows(cfg, "attention")
                and runtime.get("compute_mode") == "fast_int8" and runtime.get("attention_backend", "auto") == "auto"):
            items = plan.get("microbatch_items", 1)
            plan = dict(plan, attention_rows=moss_query_rows(plan["microbatch_token_rows"], items),
                        segmented_attention=items > 1 and (runtime.get("kernel_mode") == "experimental"
                                                            or runtime.get("moss_flash_varlen", False)))
        first = first_adapted(cfg[cfg["components"]["adapter"]])
        value = None
        if allows(cfg, "moss_cache_policy"):
            from .memory import split_plan
            from .projection_budget import placement_value

            def value(size, count):
                split = split_plan(plan, cfg, dit, size)
                if not split:
                    return (0, size, -count)
                return placement_value(split.full, size, split.depth, count, first, split.policy)
        return select(cfg, plan, free, host, initial, prefetch_scales(dit),
                      lambda used: cache_plan(plan, cfg, dit, free, used, first)[-1], fused=True, part=part,
                      cache_value=value)

    def estimate(self, cfg, parts, samples, trainable, tokens, *, optimizer_bytes=None):
        from .memory import estimate

        return estimate(cfg, parts["transformer"], samples, trainable, tokens, self.stride,
                        optimizer_bytes=optimizer_bytes)

    def measure_tokens(self, cfg, parts, samples, *, bind=False, check=None, conditions=None):
        from ...models.token_plan import Unsupported, measure

        try:
            return measure(parts["tokenizer"], cfg, samples, bind=bind, check=check, stride=self.stride,
                           conditions=conditions)
        except Unsupported as exc:
            if bind:
                raise
            return {"unavailable": str(exc)}

    def validate_prompts(self, sample, parts):
        if self.preview_prompts(sample).get("negative") == "":
            from ...models.tokenizer import validate_empty_condition

            validate_empty_condition(parts["tokenizer"])

    def preview_prompts(self, sample):
        prompts = super().preview_prompts(sample)
        if prompts and sample["guidance"] > 1:
            prompts["negative"] = sample["negative_prompt"]
        return prompts

    def cache_keys(self, cfg, parts):
        # The two variants can share identical encoders. Preserve existing v2 keys.
        runtime = cfg["runtime"]
        pillow = version("pillow")
        torch_version = version("torch")
        def batch_key(key):
            size = runtime.get(key, 1)
            return ("batch-v1", size) if size > 1 else ()

        return CacheKeys(
            latents=("flux2-mode-v2", vae_device(runtime), torch_version, parts["vae"]["digest"], version("diffusers"),
                     pillow, runtime["vae_tiling"], *batch_key("vae_batch_size")),
            text=("qwen-chat-v2", runtime["device"], torch_version, parts["text_encoder"]["digest"],
                  parts["tokenizer"]["digest"], version("transformers"),
                  token_limit_key(cfg["data"]["max_tokens"]), *batch_key("text_encoder_batch_size")),
            mask=("alpha-v1", pillow),
        )

    def cache_dtype(self, kind):
        return "BF16" if kind == "text" else "F32"

    def valid_shape(self, cfg, parts, sample, kind, shape):
        dit = parts["transformer"]["config"]
        if kind in ("latents", "mask"):
            w, h = sample["bucket"]
            channels = dit["latent_channels"] if kind == "latents" else 1
            return list(shape) == [channels, h // self.stride, w // self.stride]
        return (len(shape) == 2 and shape[1] == dit["text_dim"]
                and valid_token_count(shape[0], cfg["data"]["max_tokens"])
                and shape[0] == sample.get("text_tokens", shape[0]))

    def encoder(self, kind, run, device, pending):
        from ...models.encoders import Captions, Images

        factory = {"latents": Images, "text": Captions}[kind]
        encoder = factory(run.parts, run.cfg, device, run.emit)
        if kind == "text":
            encoder.preflight(pending, run.stopping)
        return encoder

    def build(self, run, device):
        from .training import MossSession

        return MossSession(run, device)


MODELS = (
    MossImage("moss_image_base", "MOSS-Image Base", "moss_image", "base", 16),
    MossImage("moss_image_sft", "MOSS-Image SFT", "moss_image", "sft", 16),
)
