"""The MOSS-Image parameters and cross-field checks."""

import math
from pathlib import Path

from ...files import UserError, read_json
from ...models.moss_layout import TARGETS, moss_policy
from ..base import LR_SCHEDULES, Field, optimizer_field
from ..flow import flow_fields

POLICY = moss_policy(read_json(Path(__file__).parents[2] / "models" / "profiles" / "transformer.json"))
JOINT_BLOCKS = POLICY.depth
MOSS_SCHEDULES = (*LR_SCHEDULES, "dual_cosine")

PROJECTION_FIELDS = {
    "targets": Field("all", "参与适配的联合块投影", (*TARGETS, "custom")),
    "projections": Field([], "自定义投影，选 q、k、v、o、ffn_up_gate、ffn_down，至少一项且不重复"),
    "blocks": Field([], "参与适配的联合块编号，从 0 开始，空列表表示全部"),
}

BASE_LORA_RUNTIME = {
    "runtime.moss_int8_split": Field(
        False, "实验性高值通道分离。仅用于未旋转的 MOSS-Image Base LoRA，需 CUDA、INT8 加速及自动或实验融合。"
        "第 35–39 层前馈输入的 42、1356 通道保留 BF16，其他通道独立计算 INT8 缩放，投影时加回。"
        "不改底模权重或 LoRA 分支，可能改变训练轨迹。完整续训须保持原开关。"),
}

PROJECTION_RUNTIME = {
    "runtime.moss_gate_gradient": Field(False, "SiTU 反向同时生成 BF16 适配器梯度和 INT8 编码，减少重复读取。额外暂存量化码。"),
    "runtime.moss_cache_policy": Field("legacy", "在显存上限内分配门控、QKV、输出投影和常驻权重。按成本比较重算，注意力优先先保留 QKV，驻留优先减少搬运。需重算、门控缓存且不卸载激活。",
                                       ("legacy", "cost", "qkv", "resident")),
}

LORA_RUNTIME = {
    **PROJECTION_RUNTIME,
    "runtime.lora_down": Field(
        "legacy", "MOSS LoRA 下投影。合并 QKV 使用一次 BF16 矩阵乘法，可能改变梯度累加顺序。共享 INT8 额外复用底模的"
        "逐行量化输入，按底模格式自动匹配 ConvRot。仅前向量化，反向使用原 BF16 输入和权重近似求导。"
        "需要 INT8 加速、上投影融合、零 Dropout，支持 Rank 16/32/64。完整续训沿用原选择。",
        ("legacy", "packed_qkv", "shared_int8")),
    "runtime.lora_int8_projections": Field(
        [], "哪些 LoRA 下投影共享 INT8。留空表示所有已训练的联合块投影，未选中的保留 BF16。"
        "支持 q、k、v、o、ffn_up_gate、ffn_down。只改变计算精度，不添加训练层。"),
}

LOKR_RUNTIME = {
    **PROJECTION_RUNTIME,
    "runtime.moss_lokr_backward": Field(False, "融合 LoKr 小因子反向，支持因子 8 和 16。CUDA 加速下核对输入与因子梯度，未通过时沿用原计算。"),
}

FIELDS = {
    "runtime.moss_frozen_ffn": Field(False, "冻结前缀的 INT8 上投影和 SiTU 合为一次计算，跳过宽门控中间张量。需要完整冻结层。"),
    "runtime.moss_residual_fusion": Field(False, "冻结投影直接写入门控残差，训练投影反向合并门控与 INT8 编码。需要 BF16 残差。"),
    "runtime.moss_tile_order": Field(False, "按联合 token 行数、矩阵形状和 GPU 缓存容量调整 INT8 矩阵分块遍历顺序，不改变输入精度。"),
    "runtime.moss_single_attention": Field(False, "单图无掩码 BF16 序列专用反向，支持 24 个 128 维头。启动时核对输出与梯度，失败时回退。"),
    **flow_fields(JOINT_BLOCKS),
    "training.optimizer": optimizer_field("muon"),
    "training.schedule": Field("constant", "学习率曲线。双段余弦按总更新次数 2:1 分段，首段降至首峰的 8%，"
                                "第二段以 45% 重启，末步降至 1%。前段沿用预热和保持。", MOSS_SCHEDULES),
    "training.moss_loss_by_noise": Field(
        False, "按实际加噪强度 σ 分四档记录损失和样本数。采用掩膜归一化后、损失加权前的每图误差，不修改优化目标。"),
    "training.moss_clean_end": Field(
        "off", "Clean-end 低噪声采样。进度模式逐步增加 σ≤0.5 的占比，双轮周期模式每两轮由低到高再回落，自适应模式还会参考分段损失。"
        "只用于 MOSS 原生时间分布，保留纯噪声概率和两侧条件分布。", ("off", "progress", "adaptive", "cycle")),
    "training.moss_clean_min": Field(.12, "低噪声起始占比。不会低于当前 MOSS 原分布中的低噪声占比。", (), 0, 1),
    "training.moss_clean_max": Field(.38, "低噪声最终占比上限。与纯噪声概率之和不能超过 1。", (), .01, 1),
    "training.moss_clean_window": Field(64, "自适应比较窗口，按参数更新次数统计。每侧少于 4 个样本时跳过反馈。", (), 8, 100000),
    "training.moss_residual_interval": Field(
        0, "残差诊断间隔，0 关闭。每次检查第一微批的图像位置，记录峰值相对均方根最高的层、主通道及前八通道能量占比。", (), 0, 1000000),
    "runtime.moss_residual_rotation": Field(
        False, "实验性在线 Hadamard 残差旋转。联合块内存储旋转后的残差，归一化前还原，调制后再旋转增量。"
        "不改底模文件或导出权重，增加计算量，与 MOSS 输入融合互斥。"),
    "runtime.moss_fp32_residual": Field(
        False, "MOSS 联合块残差用 FP32 保存与相加，矩阵投影沿用训练精度。额外占用显存，停用仅支持 BF16 残差的融合路径。"),
    "runtime.async_activation_offload": Field(
        False, "异步卸载重算输入，反向时提前取回下一层。需要 CUDA 加速、激活卸载与可用的锁页内存。"
        "额外使用一层预取缓冲，内存不足时请保留普通卸载。"),
    "runtime.moss_flash_varlen": Field(
        False, "同批多图文本长度不同时，打包有效图文序列，使用 Flash 变长注意力。需要 CUDA、BF16 加速和"
        "可用的 Flash 内核。启动时核对前向与梯度，不适用时沿用常规注意力。"),
    "runtime.moss_input_fusion": Field(
        False, "实验性融合 MOSS 的 RMSNorm、时间调制、可选 ConvRot 和逐行 INT8 量化。"
        "支持的前馈层还会合并 SiTU 门控和逐行编码，本机数值核对失败时保留分步计算。"
        "需要实验融合、INT8 加速，且不训练共享调制层。改变浮点归约顺序，完整续训保持一致。"),
    "runtime.nvfp4_backward": Field(
        False, "实验性 NVFP4 反向加速。仅在 MOSS 的 INT8 加速模式下，将冻结投影的输入梯度矩阵乘法改为原生四位计算。"
        "实验融合下，兼容的 ConvRot 权重还可合并逆旋转和 LoRA 输入梯度相加。"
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


def _down_projections(cfg):
    r = cfg["runtime"]
    projections = r.get("lora_int8_projections", [])
    mode = r.get("lora_down", "legacy")
    if projections:
        if mode != "shared_int8":
            raise UserError("runtime.lora_int8_projections 仅用于共享 INT8 下投影")
        if (any(type(p) is not str or p not in TARGETS["all"] for p in projections)
                or len(set(projections)) != len(projections)):
            raise UserError("runtime.lora_int8_projections 需要互不重复的 MOSS 投影名")
        r["lora_int8_projections"] = [p for p in TARGETS["all"] if p in projections]
    if mode == "legacy":
        return
    # Groups may give Q, K and V separate owners. Require at least one
    # compatible block, without excluding unrelated ranks on other blocks.
    options = cfg["lora"]
    layout = POLICY.layout(options, 0.)
    supported = {}
    for name in layout:
        rank = layout.overrides.get(name, options)["rank"]
        if rank in (16, 32, 64):
            block, _, projection = name.rpartition(".")
            supported.setdefault((block, rank), set()).add(projection)
    if mode == "packed_qkv" and not any(set("qkv") <= names for names in supported.values()):
        raise UserError("runtime.lora_down 合并 QKV 至少需要一层同时训练 Q、K、V，且三者同秩，支持 Rank 16/32/64")
    if mode == "shared_int8":
        available = set().union(*supported.values())
        if not available:
            raise UserError("runtime.lora_down 共享 INT8 至少需要一个 Rank 16/32/64 的训练投影")
        if missing := set(projections) - available:
            raise UserError("runtime.lora_int8_projections 未训练或秩不支持的投影 " + ", ".join(sorted(missing)))


def validate(cfg, explicit):
    train = cfg["training"]
    if train["loss"] != "huber" and "training.huber_delta" in explicit:
        raise UserError("huber_delta 仅在 Huber 损失下生效")
    from .clean_end import validate as validate_clean_end

    validate_clean_end(train, cfg.get("data", {}))
    POLICY.validate(cfg)
    _down_projections(cfg)
    if train["timestep"] == "moss" and train["sigma_cutoff"] < 1 and train["uniform_mix"] < 1:
        cutoff = train["sigma_cutoff"]
        threshold = (math.log((1 - cutoff) / cutoff) - train["sigma_mu"]) / train["sigma_std"]
        if threshold > 6:
            raise UserError("MOSS 分布几乎完全被截断，请增大 sigma_cutoff 或调整均值和标准差")
