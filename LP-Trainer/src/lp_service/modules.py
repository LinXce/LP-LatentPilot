"""Optional, typed inputs that take ownership of a subset of a compact node's fields."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Module:
    host: str
    title: str
    label: str
    fields: tuple[str, ...]


MODULES = {
    "lora_init": Module("new_lora", "LoRA 初始化", "初始化", (
        "lora.down_init", "lora.svd_solver", "lora.svd_slice", "lora.svd_slice_count",
    )),
    "calibration": Module("new_lora", "通道校准", "校准", (
        "lora.svd_drop_loud", "lora.channel_stats", "lora.channel_mean", "lora.calibration_samples",
    )),
    "layers": Module("new_lora", "训练层选择器", "训练范围", (
        "lora.blocks", "lora.targets", "lora.projections",
    )),
    "batch": Module("train", "训练批次", "批次", (
        "training.batch_size", "training.gradient_accumulation_steps", "training.max_batch_tokens",
        "training.dynamic_batch_size", "training.token_bucketing", "training.drop_last",
    )),
    "dit": Module("model", "DiT 加载器", "DiT", ("model.transformer",)),
    "text_encoder": Module("model", "文本编码器", "文本编码器", ("model.text_encoder",)),
    "tokenizer": Module("model", "分词器", "分词器", ("model.tokenizer",)),
    "vae": Module("model", "VAE 编解码器", "VAE", ("model.vae",)),
    "caption": Module("subset", "文本标签", "文本标签", (
        "data.caption_format", "data.fixed_caption", "data.caption_extension", "data.prefix", "data.suffix",
    )),
    "augment": Module("subset", "图像增强", "增强", ("data.flip", "data.alpha_mask")),
    "buckets": Module("dataset", "分辨率与分桶", "尺寸", ("data.resolution", "data.megapixels", "data.buckets")),
    "validation": Module("dataset", "验证集", "验证", (
        "data.validation_split", "data.validation_seed", "data.validation_every", "data.validation_limit",
    )),
    "cache": Module("runtime", "编码缓存", "缓存", (
        "runtime.cache_dir", "runtime.ram_cache_mib", "runtime.vae_encode_cpu", "runtime.vae_batch_size",
        "runtime.text_encoder_batch_size", "runtime.prefetch_batches",
    )),
    "precision": Module("runtime", "计算与精度", "计算", (
        "runtime.device", "runtime.compute_mode", "runtime.kernel_mode", "training.precision", "runtime.base_storage",
    )),
    "kernels": Module("precision", "融合算子", "算子", ("runtime.kernel_mode",)),
    "schedule": Module("optimizer", "学习率调度", "调度", (
        "training.schedule", "training.warmup_steps", "training.warmup_ratio", "training.min_lr_ratio",
    )),
    "noise": Module("train", "时间步采样", "时间步", (
        "training.timestep", "training.sigma_mu", "training.sigma_std", "training.sigma_cutoff",
        "training.uniform_mix", "training.full_noise_prob", "training.time_shift",
    )),
    "loss": Module("train", "损失函数", "损失", (
        "training.loss", "training.weighting", "training.huber_delta",
    )),
    "ema": Module("train", "EMA 平滑", "EMA", ("training.ema_window", "training.ema_device")),
    "grad_monitor": Module("train", "梯度监控", "梯度监控", (
        "training.gradient_every", "training.gradient_top_k",
    )),
    "prompts": Module("sample", "采样提示词", "提示词", (
        "sample.prompts", "sample.negative_prompt", "sample.seed",
    )),
}
