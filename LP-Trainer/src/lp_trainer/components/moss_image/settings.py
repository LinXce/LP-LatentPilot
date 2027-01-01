"""The MOSS-Image parameters and cross-field checks."""

import math
from pathlib import Path

from ...files import UserError, read_json
from ...models.moss_layout import TARGETS, moss_policy
from ..base import Field, optimizer_field
from ..flow import flow_fields

POLICY = moss_policy(read_json(Path(__file__).parents[2] / "models" / "profiles" / "transformer.json"))
JOINT_BLOCKS = POLICY.depth

PROJECTION_FIELDS = {
    "targets": Field("all", "参与适配的联合块投影", (*TARGETS, "custom")),
    "projections": Field([], "自定义投影，选 q、k、v、o、ffn_up_gate、ffn_down，至少一项且不重复"),
    "blocks": Field([], "参与适配的联合块编号，从 0 开始，空列表表示全部"),
}

FIELDS = {
    **flow_fields(JOINT_BLOCKS),
    "training.optimizer": optimizer_field("muon"),
    "runtime.nvfp4_backward": Field(
        False, "实验性 NVFP4 反向加速。仅在 MOSS 的 INT8 加速模式下，将冻结投影的输入梯度矩阵乘法改为原生四位计算。"
        "需支持 NVFP4 的 NVIDIA Blackwell 和匹配的 PyTorch、CUDA。前向、适配器参数与导出精度不变，"
        "训练轨迹会改变。完整续训须保持原开关，不支持时请关闭。"),
    "model.transformer": Field("", "优先使用的 DiT 目录或 safetensors 文件", path=True),
    "model.text_encoder": Field("", "本地 Qwen3.5 目录或分件权重", path=True),
    "model.tokenizer": Field("", "本地 tokenizer 及聊天模板目录", path=True),
    "model.vae": Field("", "本地 Flux2 VAE 目录或分件权重", path=True),
    "training.timestep": Field("moss", "流匹配时间采样方式", ("moss", "uniform", "logit_normal")),
    "training.sigma_mu": Field(-1.09, "MOSS 或 logit-normal 采样的正态均值", (), -10, 10),
    "training.sigma_std": Field(0.95, "正态标准差", (), 0.01, 10),
    "training.sigma_cutoff": Field(0.95, "MOSS 时间分布截断上界，1 不截断", (), 0.01, 1),
    "training.uniform_mix": Field(0.01, "MOSS 采样时混入均匀分布的概率", (), 0, 1),
    "sample.shift": Field(5.0, "MOSS 采样时间偏移", (), 0.1, 50),
    "sample.skip_layer": Field(22, "负向分支跳过的层号，-1 关闭", (), -1, JOINT_BLOCKS - 1),
}


def validate(cfg, explicit):
    train = cfg["training"]
    if train["loss"] != "huber" and "training.huber_delta" in explicit:
        raise UserError("huber_delta 仅在 Huber 损失下生效")
    POLICY.validate(cfg)
    if train["timestep"] == "moss" and train["sigma_cutoff"] < 1 and train["uniform_mix"] < 1:
        cutoff = train["sigma_cutoff"]
        threshold = (math.log((1 - cutoff) / cutoff) - train["sigma_mu"]) / train["sigma_std"]
        if threshold > 6:
            raise UserError("MOSS 分布几乎完全被截断，请增大 sigma_cutoff 或调整均值和标准差")
