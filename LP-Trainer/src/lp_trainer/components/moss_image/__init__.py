"""MOSS-Image Base and SFT share an implementation, but pin distinct assets."""

from importlib.metadata import version

from ...data.tokens import token_limit_key, valid_token_count
from ...files import UserError
from ..base import BaseModel, CacheKeys, Requirement, Support
from . import settings
from .policy import resolve_layout

_FAST_REQUIREMENTS = tuple(
    Requirement("runtime.compute_mode", mode, key, value, message)
    for mode in settings.FAST_MODES
    for key, value, message in (
        ("runtime.device", "cuda", "训练加速需要 CUDA 设备"),
        ("training.precision", "bf16", "训练加速需要 BF16 训练精度"),
    )
)


class MossImage(BaseModel):
    support = tuple(Support(
        method, optimizers=("adamw", "lion", "muon"), storage=("native", "int8", "fp8"), objective="flow_matching", sampler="euler",
        requirements=(
            *_FAST_REQUIREMENTS,
            Requirement("sample.decode_device", "cuda", "runtime.device", "cuda",
                        "CPU 训练需要使用 CPU 或自动解码"),
            Requirement("runtime.activation_offload", True, "training.gradient_checkpointing", True,
                        "activation_offload 需要开启梯度重算"),
        ),
        memory_fields=("training.gradient_checkpointing", "runtime.offload_blocks",
                       "runtime.activation_offload", "runtime.auto_offload", "runtime.vae_tiling",
                       "runtime.text_reserve_gib", "runtime.train_reserve_gib", "runtime.ram_cache_mib"),
    ) for method in ("lora", "lokr"))

    def infer_variant(self, model, base):
        from ...models.discovery import infer_variant

        paths = {key: str((base / value).resolve()) for key in ("root", "transformer")
                 if isinstance(value := model.get(key), str) and value.strip() and "\0" not in value}
        return infer_variant(paths)

    def fields(self):
        return settings.FIELDS.copy()

    def validate_config(self, cfg, explicit):
        settings.validate(cfg, explicit)

    def projection_fields(self):
        return settings.PROJECTION_FIELDS.copy()

    def plan(self, model):
        from ...models.discovery import plan_models

        return plan_models(model, self.variant)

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
        return resolve_layout(dit, options, cfg.get("training", {}).get("learning_rate", 1e-4))

    def estimate(self, cfg, parts, samples, trainable, tokens):
        from .memory import estimate

        return estimate(cfg, parts["transformer"], samples, trainable, tokens, self.stride)

    def measure_tokens(self, cfg, parts, samples, *, bind=False, check=None):
        from ...models.token_plan import Unsupported, measure

        try:
            return measure(parts["tokenizer"], cfg, samples, bind=bind, check=check, stride=self.stride)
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
        common = (runtime["device"], version("torch"))
        def batch_key(key):
            size = runtime.get(key, 1)
            return ("batch-v1", size) if size > 1 else ()

        return CacheKeys(
            latents=("flux2-mode-v2", *common, parts["vae"]["digest"], version("diffusers"),
                     pillow, runtime["vae_tiling"], *batch_key("vae_batch_size")),
            text=("qwen-chat-v2", *common, parts["text_encoder"]["digest"],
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
