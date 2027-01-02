"""Static fields and explicit request guards. No torch import in the catalog process."""

from ..components.adapters.base import uses_dropout
from ..components.base import Field
from ..files import UserError
from .registry import MOSS, MOSS_OPTIONS, allows, reason

RUNTIME_FIELDS = {
    "runtime.kernel_profile": Field(
        False, "记录预热后最多 32 次更新的数据准备、前向、反向、优化器和 EMA 等耗时。诊断会增加少量开销，可在续训时切换。"),
    "runtime.lora_forward": Field(
        "auto", "INT8 加速下，尝试把 LoRA 上投影与底模输出相加合并计算。关闭后也停用 LoRA 的输入梯度融合和门控缓存，不影响 LoKr。",
        ("auto", "legacy")),
    "runtime.lora_backward": Field(
        "auto", "LoRA 上投影融合启用时，尝试将低秩分支的输入梯度直接累加到独占的底模梯度。参数梯度仍由原算子计算。",
        ("auto", "legacy")),
    "runtime.lokr_mix": Field(
        "auto", "MOSS LoKr 在 BF16 或 INT8 加速下融合小因子矩阵乘法。需要实际因子 8 或 16、无 Dropout 和自动或 BF16 适配器精度。"
        "关闭后仍可独立使用残差融合。", ("auto", "legacy")),
    "runtime.lokr_projection": Field(
        "auto", "在 MOSS LoKr 的 INT8 投影中合并残差缩放与相加。需要 INT8 矩阵融合，关闭后也停用依赖它的前馈门控缓存。"
        "不影响因子混合。", ("auto", "legacy")),
    "runtime.norm_rope": Field(
        "auto", "MOSS 和 Anima 在加速模式下尝试融合 Q/K 归一化与旋转位置编码。仅支持符合条件的 128 维注意力头。"
        "关闭后仍会分别执行归一化与位置编码。", ("auto", "legacy")),
    "runtime.int8_decode": Field(
        "auto", "INT8 矩阵计算产生独立的整数结果时，尝试向量化反量化。已融合反量化的矩阵乘法无需走此路径。"
        "关闭不影响梯度量化和 ConvRot。", ("auto", "legacy")),
    "runtime.convrot": Field(
        "auto", "对自带 256 通道旋转的 INT8 权重尝试融合激活编码和逆旋转。普通 INT8 无需此项。"
        "关闭后按原步骤执行必要的旋转，NVFP4 仍使用自身的反向计算。", ("auto", "legacy")),
    "runtime.fp8_decode": Field(
        "auto", "使用 FP8 E4M3 或 E5M2 权重时尝试直接解码为 BF16。沿用原有加速模式的独立开关，不转换底模存储格式。"
        "关闭后按块转换。", ("auto", "legacy")),
    "runtime.fp8_gemm": Field(
        "off", "实验选项。需要 CUDA、SM 8.9 及以上、BF16 加速和 FP8 投影，可用 FP8 底模或将底模存储设为 FP8。"
        "仅前向将冻结投影输入逐行量化为 E4M3，前向与反向还量化计算输入梯度时的上游梯度。"
        "两者均可能改变训练结果。短序列、布局或编译校验不通过时退回 BF16。适配器和采样沿用原精度。",
        ("off", "forward", "full")),
    "runtime.grouped_gemm": Field(
        "off", "实验选项。需要 CUDA SM 8.0 及以上、BF16 加速和 W4A8 或 W6A8 主干。支持 G16、ConvRot 256。"
        "仅前向对输入做 INT8 量化，前向与反向还会量化上游梯度，长序列反向显存可能增加。"
        "会改变训练数值。少于 512 行、布局不适配或本机校验失败时使用 BF16。适配器和采样保持原精度。",
        ("off", "forward", "full")),
    "runtime.nvfp4_forward": Field(
        False, "实验选项。需要 NVFP4 投影、CUDA SM 12.0 或 12.1 和 BF16 加速。可直接使用四位文件或加载时量化。"
        "将输入及量化残差分别编码为四位，复用冻结权重并在一次乘法中累加。会改变前向数值。"
        "短序列或不匹配的布局改用常规计算。输入梯度与采样仍用 BF16 解码。"),
    "runtime.int8_gemm": Field(
        "auto", "INT8 加速下，将矩阵乘法和反量化合并，省去完整的 INT32 中间结果。自动只选已验证的设备和形状。"
        "反向可在读取时分块转置，节省整张权重副本。未通过本机校验时继续使用原转置路径。"
        "MOSS LoKr 可在输出缓冲区内合并缩放与相加。优先融合会尝试更多形状，仍须通过本机数值校验。"
        "启用实验融合时，MOSS 在已适配的设备上还会按矩阵尺寸与 L2 容量选择分组遍历。", ("auto", "legacy", "fused")),
    "runtime.ffn_chunk_rows": Field(
        -1, "MOSS LoRA 使用梯度重算时的前馈分块行数。-1 自动，0 关闭，正数按微批内的总 Token 行数分块，"
        "每个样本至少一行。只切分前馈计算，保留完整注意力。过小会增加重算和搬运开销。", minimum=-1),
    "runtime.ffn_gate_cache": Field(
        True, "MOSS 在 INT8 加速下复用前馈门控激活，减少重算。需要 LoRA 上投影融合或 LoKr 残差融合、梯度重算和可用的激活缓存。"
        "LoKr 需连续覆盖末段前馈投影。因子 8 支持 Rank 16/32/64，因子 16 支持 Rank 0 或 16 至 192 间的 16 的倍数。"
        "分块或卸载激活时不复用门控。"),
    "runtime.attention_backend": Field(
        "auto", "加速训练使用的 PyTorch 注意力后端优先级。设备、数据类型或掩码不支持时会自动换用可用实现。"
        "MOSS 在适配设备上使用自动后端、INT8 加速和实验融合时，可合并单图查询补齐或按图跳过变长文本的填充键。"
        "数学实现处理长序列会占用更多显存。", ("auto", "flash", "cudnn", "efficient", "math")),
    "runtime.weight_prefetch": Field(
        "auto", "加速训练时预取冻结权重。自动卸载和自适应显存调度配合自动重算时，先用双缓冲，"
        "按实际等待时间决定是否试用三缓冲或增加驻留。优先重叠允许 MOSS 在更多设备上尝试门控复用。"
        "极低显存模式可预取 INT8 投影。关闭不影响数据批次预读。",
        ("auto", "off", "overlap")),
}

MUON_UPDATE = Field(
    "auto", "Muon 分组更新时融合动量与权重写回。自动模式下 FP32 动量仅尝试行数大于列数的矩阵，"
    "INT8 动量也尝试方阵和宽矩阵。优先融合尝试所有形状，校验失败保留分组更新和所选精度。", ("auto", "legacy", "fused"))


def validate_requests(cfg):
    """Reject contradictory *explicit* requests. Device and tensor support is checked in the worker."""
    r, t = cfg["runtime"], cfg["training"]
    for key, title in MOSS_OPTIONS.items():
        if r.get(key, "legacy") in ("legacy", False):
            continue
        if why := reason(cfg, key):
            hints = {"cache": "需要激活缓存并关闭激活卸载", "residual": "请关闭 FP32 残差与残差旋转",
                     "adapter": "请检查微调算法、因子、适配器精度和 Dropout",
                     "attention_backend": "请将注意力设为自动或高效",
                     "precision": "需要 BF16 训练，门控梯度编码还需关闭 NVFP4 反向",
                     "checkpointing": "请开启梯度重算和门控缓存", "low_vram": "请关闭极低显存模式",
                     "forward_disabled": "请开启适配器投影融合"}
            raise UserError(f"runtime.{key} {title} " + hints.get(why, "请检查 CUDA 加速模式、融合算子和 INT8 矩阵融合"))
    if t["muon_update"] == "fused" and not allows(cfg, "muon_update"):
        raise UserError("training.muon_update 优先融合需要加速模式、启用融合算子并开启 Muon 分组更新")
    if r.get("nvfp4_backward") and not allows(cfg, "nvfp4_backward"):
        raise UserError("runtime.nvfp4_backward 需要 MOSS、CUDA、INT8 加速并启用融合算子")
    if r.get("fp8_gemm", "off") != "off" and not allows(cfg, "fp8_gemm"):
        raise UserError("runtime.fp8_gemm 需要 CUDA、BF16 加速并启用融合算子")
    if r.get("grouped_gemm", "off") != "off" and not allows(cfg, "grouped_gemm"):
        raise UserError("runtime.grouped_gemm 需要 CUDA、BF16 加速并启用融合算子")
    if r.get("nvfp4_forward") and not allows(cfg, "nvfp4_forward"):
        raise UserError("runtime.nvfp4_forward 需要 CUDA、BF16 加速并启用融合算子")
    if r.get("async_activation_offload") and not allows(cfg, "async_activation_offload"):
        raise UserError("runtime.async_activation_offload 需要 MOSS、CUDA 加速、融合算子和激活卸载")
    if r.get("moss_flash_varlen") and not allows(cfg, "moss_flash_varlen"):
        raise UserError("runtime.moss_flash_varlen 需要 MOSS、CUDA 加速、融合算子、BF16 以及自动或 Flash 注意力")
    if r.get("moss_int8_split") and not allows(cfg, "moss_int8_split"):
        raise UserError("runtime.moss_int8_split 需要 MOSS-Image Base、LoRA（关闭 DoRA）、CUDA、INT8 加速并启用融合算子")
    if cfg.get("lora", {}).get("dora") and (r.get("lora_down", "legacy") != "legacy" or
            any(r.get(key) == "fused" for key in ("lora_forward", "lora_backward"))):
        raise UserError("DoRA 需要独立的方向和幅度分支，请关闭专用 LoRA 下投影并将上下投影融合设为自动")
    if r.get("lora_down", "legacy") != "legacy" and not allows(cfg, "lora_down"):
        raise UserError("runtime.lora_down 需要 MOSS LoRA、CUDA、INT8 加速、上投影融合、自动或 BF16 适配器精度，"
                        "并将 LoRA 的所有 dropout 设为 0")
    if r.get("moss_input_fusion") and (r.get("moss_fp32_residual") or r.get("moss_residual_rotation")):
        raise UserError("runtime.moss_input_fusion 与 FP32 残差或在线残差旋转互斥，请关闭输入融合")
    if r.get("moss_input_fusion") and not allows(cfg, "moss_input"):
        raise UserError("runtime.moss_input_fusion 需要 MOSS、CUDA、INT8 加速和实验融合，且不能训练共享调制层")
    if r.get("int8_gemm") == "fused" and not allows(cfg, "int8_gemm"):
        raise UserError("runtime.int8_gemm 优先融合需要 INT8 加速并启用融合算子")
    if r.get("weight_prefetch") == "overlap" and not allows(cfg, "weight_prefetch"):
        raise UserError("runtime.weight_prefetch 优先重叠需要加速模式并启用融合算子")
    if r.get("attention_backend", "auto") != "auto" and not allows(cfg, "attention"):
        raise UserError("runtime.attention_backend 指定优先级需要加速模式并启用融合算子")
    if r.get("ffn_chunk_rows", -1) > 0:
        if cfg["components"]["base_model"] not in MOSS or cfg["components"]["adapter"] != "lora":
            raise UserError("runtime.ffn_chunk_rows 自定义行数需要 MOSS 和 LoRA")
        if not allows(cfg, "ffn_chunks") or not t["gradient_checkpointing"]:
            raise UserError("runtime.ffn_chunk_rows 自定义行数需要加速模式、启用融合算子和梯度重算")
        if uses_dropout(cfg["lora"]) or cfg["lora"].get("mod_rank"):
            raise UserError("runtime.ffn_chunk_rows 自定义行数需要将 LoRA 的所有 dropout 与 mod_rank 设为 0")
