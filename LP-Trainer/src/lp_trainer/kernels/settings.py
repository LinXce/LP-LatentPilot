"""Static fields and explicit request guards. No torch import in the catalog process."""

from ..components.adapters.base import uses_dropout
from ..components.base import Field
from ..files import UserError
from .registry import MOSS, allows

RUNTIME_FIELDS = {
    "runtime.kernel_profile": Field(
        False, "记录预热后最多 32 次更新的数据准备、前向、反向、优化器和 EMA 等耗时。诊断会增加少量开销，可在续训时切换。"),
    "runtime.lora_forward": Field(
        "auto", "INT8 加速下，尝试把 LoRA 上投影与底模输出相加合并计算。关闭后也停用 LoRA 的输入梯度融合和门控缓存，不影响 LoKr。",
        ("auto", "legacy")),
    "runtime.lora_backward": Field(
        "auto", "LoRA 上投影融合启用时，尝试将低秩分支的输入梯度直接累加到独占的底模梯度。参数梯度仍由原算子计算。",
        ("auto", "legacy")),
    "runtime.int8_gemm": Field(
        "auto", "INT8 加速下，将矩阵乘法和反量化合并，省去完整的 INT32 中间结果。自动只选已验证的设备和形状。"
        "MOSS LoKr 可在输出缓冲区内合并缩放与相加。优先融合会尝试更多形状，仍须通过本机数值校验。", ("auto", "legacy", "fused")),
    "runtime.ffn_chunk_rows": Field(
        -1, "MOSS LoRA 使用梯度重算时的前馈分块行数。-1 自动，0 关闭，正数按微批内的总 Token 行数分块，"
        "每个样本至少一行。只切分前馈计算，保留完整注意力。过小会增加重算和搬运开销。", minimum=-1),
    "runtime.ffn_gate_cache": Field(
        True, "MOSS 在 INT8 加速下复用前馈门控激活，减少重算。需要 LoRA 上投影融合或 LoKr 残差融合、梯度重算和可用的激活缓存。"
        "LoKr 支持分解因子 8、Rank 16/32/64 和连续末段前馈投影。分块或卸载激活时不复用门控。"),
    "runtime.attention_backend": Field(
        "auto", "加速训练使用的 PyTorch 注意力后端优先级。设备、数据类型或掩码不支持时会自动换用可用实现。"
        "数学实现处理长序列会占用更多显存。", ("auto", "flash", "cudnn", "efficient", "math")),
    "runtime.weight_prefetch": Field(
        "auto", "加速训练时提前搬运下一份冻结权重。自动按设备、显存和主存余量决策。优先重叠允许 MOSS 在更多设备上"
        "尝试用额外卸载换取门控复用。显存优先下仅尝试 INT8 投影预取。关闭不影响数据批次预读。",
        ("auto", "off", "overlap")),
}

MUON_UPDATE = Field(
    "auto", "Muon 分组更新时融合动量与权重写回，保留原有的 Newton–Schulz 迭代。自动优先处理高矩阵。"
    "优先融合也尝试宽矩阵，校验失败则沿用原有分组更新。", ("auto", "legacy", "fused"))


def validate_requests(cfg):
    """Reject contradictory *explicit* requests. Device and tensor support is checked in the worker."""
    r, t = cfg["runtime"], cfg["training"]
    if t["muon_update"] == "fused" and not allows(cfg, "muon_update"):
        raise UserError("training.muon_update 优先融合需要加速模式、启用融合算子并开启 Muon 分组更新")
    if r.get("nvfp4_backward") and not allows(cfg, "nvfp4_backward"):
        raise UserError("runtime.nvfp4_backward 需要 MOSS、CUDA、INT8 加速并启用融合算子")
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
