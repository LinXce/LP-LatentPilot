"""Optional, typed inputs that take ownership of a subset of a compact node's fields."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Module:
    host: str
    title: str
    label: str
    fields: tuple[str, ...]


KERNEL_PARTS = {
    # Stable v1 socket IDs keep editable graphs, presets and shared parameters intact.
    "lora_kernel": Module("kernels", "LoRA / LoKr 算子", "LoRA / LoKr", (
        "runtime.lora_forward", "runtime.lora_down", "runtime.lora_int8_projections", "runtime.lora_backward",
        "runtime.lokr_mix", "runtime.lokr_projection", "runtime.moss_lokr_backward")),
    "int8_kernel": Module("kernels", "低精度计算", "低精度", (
        "runtime.int8_gemm", "runtime.moss_tile_order", "runtime.int8_decode", "runtime.convrot", "runtime.fp8_decode", "runtime.fp8_gemm",
        "runtime.nvfp4_forward", "runtime.grouped_gemm",
        "runtime.moss_int8_split", "runtime.moss_input_fusion", "runtime.nvfp4_backward")),
    "ffn_kernel": Module("kernels", "FFN 分块与缓存", "前馈", (
        "runtime.ffn_chunk_rows", "runtime.ffn_gate_cache", "runtime.moss_cache_policy",
        "runtime.moss_frozen_ffn", "runtime.moss_gate_gradient")),
    "attention_kernel": Module("kernels", "注意力后端", "注意力", (
        "runtime.attention_backend", "runtime.moss_flash_varlen", "runtime.moss_single_attention")),
    "norm_kernel": Module("kernels", "归一化与位置编码", "归一化与旋转", (
        "runtime.norm_rope", "runtime.moss_residual_fusion", "runtime.moss_residual_rotation")),
}
KERNEL_FIELDS = ("runtime.kernel_mode", "runtime.kernel_profile",
                 *(key for part in KERNEL_PARTS.values() for key in part.fields))
ACCELERATION = ("auto", "speed", "memory", "precision", "compatible", "custom")


DTYPE_FIELDS = ("training.precision", "training.adapter_precision", "runtime.base_storage", "runtime.moss_fp32_residual")
WARMUP_FIELDS = ("training.warmup_steps", "training.warmup_ratio", "training.warmup_start_ratio")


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
    "augment": Module("subset", "图像增强", "增强", ("data.flip", "data.alpha_mask", "data.mask_directory",
                                                   "data.mask_invert", "data.mask_floor")),
    "buckets": Module("dataset", "分辨率与分桶", "尺寸", (
        "data.resolution", "data.megapixels", "data.resolutions", "data.buckets", "data.bucket_step")),
    "validation": Module("dataset", "验证集", "验证", (
        "data.validation_split", "data.validation_seed", "data.validation_every", "data.validation_limit",
    )),
    "cache": Module("runtime", "编码缓存", "缓存", (
        "runtime.cache_dir", "runtime.ram_cache_mib", "runtime.vae_encode_cpu", "runtime.vae_batch_size",
        "runtime.text_encoder_batch_size", "runtime.prefetch_batches",
    )),
    "precision": Module("runtime", "计算与精度", "计算", (
        "runtime.device", "runtime.compute_mode", *KERNEL_FIELDS, *DTYPE_FIELDS,
    )),
    "dtypes": Module("precision", "训练精度", "精度", DTYPE_FIELDS),
    "kernels": Module("precision", "融合算子", "算子", KERNEL_FIELDS),
    **KERNEL_PARTS,
    "transfer": Module("runtime", "权重与激活搬运", "搬运", ("runtime.weight_prefetch", "runtime.async_activation_offload")),
    "muon_kernel": Module("optimizer", "优化器算子", "优化器算子", (
        "training.adamw_update", "training.muon_batch", "training.muon_update",
        "training.muon_momentum_precision", "training.muon_orthogonalization_precision")),
    "schedule": Module("optimizer", "学习率调度", "调度", (
        "training.schedule", *WARMUP_FIELDS, "training.min_lr_ratio", "training.hold_steps",
        "training.lr_cycles", "training.lr_power",
    )),
    "warmup": Module("schedule", "学习率预热", "预热", WARMUP_FIELDS),
    "update_limits": Module("optimizer", "权重衰减与梯度裁剪", "更新约束", (
        "training.weight_decay", "training.max_grad_norm",
    )),
    "noise": Module("train", "时间步采样", "时间步", (
        "training.timestep", "training.sigma_mu", "training.sigma_std", "training.sigma_cutoff",
        "training.uniform_mix", "training.full_noise_prob", "training.time_shift",
        "training.moss_clean_end", "training.moss_clean_min", "training.moss_clean_max", "training.moss_clean_window",
    )),
    "loss": Module("train", "损失函数", "损失", (
        "training.loss", "training.weighting", "training.huber_delta", "training.moss_loss_by_noise",
    )),
    "ema": Module("train", "EMA 平滑", "EMA", ("training.ema_window", "training.ema_device")),
    "grad_monitor": Module("train", "梯度监控", "梯度监控", (
        "training.gradient_every", "training.gradient_top_k", "training.moss_residual_interval",
    )),
    "prompts": Module("sample", "采样提示词", "提示词列表", (
        "sample.prompts", "sample.negative_prompt", "sample.seed",
    )),
}
