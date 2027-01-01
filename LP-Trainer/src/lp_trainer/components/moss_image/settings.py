"""The MOSS-Image parameters and cross-field checks."""

import math

from ...files import UserError
from ...models.moss_layout import TARGETS, selected_projections
from ..base import Field

JOINT_BLOCKS = 42
FAST_MODES = ("fast_bf16", "fast_int8")

PROJECTION_FIELDS = {
    "targets": Field("all", "参与适配的联合块投影", (*TARGETS, "custom")),
    "projections": Field([], "自定义投影，选 q、k、v、o、ffn_up_gate、ffn_down，至少一项且不重复"),
    "blocks": Field([], "参与适配的联合块编号，从 0 开始，空列表表示全部"),
}

FIELDS = {
    "model.transformer": Field("", "优先使用的 DiT 目录或 safetensors 文件", path=True),
    "model.text_encoder": Field("", "本地 Qwen3.5 目录或分件权重", path=True),
    "model.tokenizer": Field("", "本地 tokenizer 及聊天模板目录", path=True),
    "model.vae": Field("", "本地 Flux2 VAE 目录或分件权重", path=True),
    "training.timestep": Field("moss", "流匹配时间采样方式", ("moss", "uniform", "logit_normal")),
    "training.sigma_mu": Field(-1.09, "MOSS 或 logit-normal 采样的正态均值", (), -10, 10),
    "training.sigma_std": Field(0.95, "正态标准差", (), 0.01, 10),
    "training.sigma_cutoff": Field(0.95, "MOSS 时间分布截断上界，1 不截断", (), 0.01, 1),
    "training.uniform_mix": Field(0.01, "MOSS 采样时混入均匀分布的概率", (), 0, 1),
    "training.full_noise_prob": Field(0.0, "直接训练纯噪声端点的概率", (), 0, 1),
    "training.time_shift": Field(1.0, "训练 sigma 偏移，1 保持原始分布", (), 0.01, 100),
    "training.loss": Field("mse", "速度预测损失", ("mse", "mae", "huber")),
    "training.huber_delta": Field(1.0, "Huber 损失转折点", (), 1e-6, 1000),
    "training.weighting": Field("none", "按速度、干净样本或噪声空间加权", ("none", "x0", "eps")),
    "runtime.text_reserve_gib": Field(3.0, "文本编码为激活与换入层保留的显存", (), 1, 128),
    "runtime.compute_mode": Field(
        "deterministic",
        "默认沿用确定性训练。BF16 加速优先使用融合算子和高效注意力。实验性 INT8 加速还会"
        "逐行量化冻结投影的输入和反向梯度，需要 INT8 底模或 INT8 存储。加速模式仅用于 CUDA "
        "和 BF16，结果可能有数值差异。完整续训须使用原模式。",
        ("deterministic", *FAST_MODES),
    ),
    "runtime.offload_blocks": Field(0, "保留在 CPU、按需传入显卡的冻结 DiT 块数", (), 0, JOINT_BLOCKS),
    "runtime.base_storage": Field("native", "浮点 DiT 投影的存储精度，已量化文件保持原格式",
                                  ("native", "int8", "fp8")),
    "runtime.activation_offload": Field(False, "将梯度重算需要的块输入保留在 CPU"),
    "runtime.auto_offload": Field(False, "按可用显存和预留量增加 CPU 卸载层数"),
    "runtime.train_reserve_gib": Field(4.5, "自动卸载时为激活、优化器和临时权重预留显存", (), 1, 128),
    "runtime.vae_tiling": Field(False, "大图分块编码与解码，降低 VAE 峰值显存"),
    "sample.steps": Field(50, "Euler 去噪步数", (), 1, 200),
    "sample.guidance": Field(3.0, "CFG 引导系数，1 关闭负向分支", (), 1, 30),
    "sample.shift": Field(5.0, "MOSS 采样时间偏移", (), 0.1, 50),
    "sample.skip_layer": Field(22, "负向分支跳过的层号，-1 关闭", (), -1, JOINT_BLOCKS - 1),
    "sample.decode_device": Field("auto", "解码设备，auto 在显存不足时回退 CPU",
                                  ("auto", "cpu", "cuda")),
}


def validate(cfg, explicit):
    train = cfg["training"]
    if train["loss"] != "huber" and "training.huber_delta" in explicit:
        raise UserError("huber_delta 仅在 Huber 损失下生效")
    method = cfg["components"]["adapter"]
    selected_projections(cfg[method]["targets"], cfg[method].get("projections", ()))
    from .policy import validate_groups
    validate_groups(cfg[method], JOINT_BLOCKS)
    if groups := cfg[method].get("groups"):
        cfg[method]["groups"] = [{k: float(v) if k in ("alpha", "learning_rate") else v
                                  for k, v in group.items()} for group in groups]
    blocks = cfg[method]["blocks"]
    if any(type(i) is not int or not 0 <= i < JOINT_BLOCKS for i in blocks) or len(set(blocks)) != len(blocks):
        raise UserError(f"{method}.blocks 需要不重复的整数层号 0 到 {JOINT_BLOCKS - 1}")
    if train["timestep"] == "moss" and train["sigma_cutoff"] < 1 and train["uniform_mix"] < 1:
        cutoff = train["sigma_cutoff"]
        threshold = (math.log((1 - cutoff) / cutoff) - train["sigma_mu"]) / train["sigma_std"]
        if threshold > 6:
            raise UserError("MOSS 分布几乎完全被截断，请增大 sigma_cutoff 或调整均值和标准差")
