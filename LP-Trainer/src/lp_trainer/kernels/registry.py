"""One immutable capability table, no CUDA probes while editing a workflow.

A candidate is permission to try an implementation. The worker still has to
validate the actual tensors, workspace and numerical contract on that device.
"""
from dataclasses import dataclass
from types import MappingProxyType

from ..components.adapters.base import uses_dropout


@dataclass(frozen=True)
class Operator:
    title: str
    modes: tuple = ("fast_int8", "fast_bf16")
    models: tuple = ()
    adapters: tuple = ()
    optimizer: str = ""
    switch: str = ""

    def reason(self, cfg):
        runtime = cfg["runtime"]
        components = cfg.get("components", {})
        if runtime.get("device", "cuda") != "cuda":
            return "cpu"
        if runtime.get("compute_mode", "deterministic") not in self.modes:
            return "mode"
        if runtime.get("kernel_mode", "auto") == "legacy":
            return "legacy"
        settings = cfg.get("training", {}) if self.optimizer else runtime
        if self.switch and settings.get(self.switch) in ("legacy", "off", False):
            return "disabled"
        if self.models and components.get("base_model", "moss_image_base") not in self.models:
            return "model"
        if self.adapters and components.get("adapter", "lora") not in self.adapters:
            return "adapter"
        if self.optimizer and settings.get("optimizer") != self.optimizer:
            return "optimizer"
        if self.optimizer == "muon" and not settings.get("muon_batch", True):
            return "unbatched"
        return ""


MOSS = ("moss_image_base", "moss_image_sft")
INT8 = ("fast_int8",)
OPERATORS = MappingProxyType({
    "muon_update": Operator("Muon 动量和参数更新", optimizer="muon", switch="muon_update"),
    "attention": Operator("注意力后端"),
    "weight_prefetch": Operator("权重预取", switch="weight_prefetch"),
    "norm_rope": Operator("Q/K 归一化与旋转", models=(*MOSS, "anima")),
    "int8_gemm": Operator("INT8 矩阵乘法与反量化", modes=INT8, switch="int8_gemm"),
    "nvfp4_backward": Operator("NVFP4 冻结层反向", modes=INT8, models=MOSS, switch="nvfp4_backward"),
    "int8_decode": Operator("INT8 向量反量化", modes=INT8),
    "lokr_mix": Operator("LoKr 因子混合", models=MOSS, adapters=("lokr",)),
    "lokr_projection": Operator("LoKr 残差融合", models=MOSS, modes=INT8, adapters=("lokr",), switch="int8_gemm"),
    "lora_backward": Operator("LoRA 输入梯度融合", modes=INT8, adapters=("lora",), switch="lora_backward"),
    "lora_forward": Operator("LoRA 上投影融合", modes=INT8, adapters=("lora",), switch="lora_forward"),
    "ffn_chunks": Operator("分块前馈", models=MOSS, adapters=("lora",)),
    "ffn_gate": Operator("前馈门控缓存", modes=INT8, models=MOSS, adapters=("lora", "lokr"), switch="ffn_gate_cache"),
})


def allows(cfg, key):
    return not reason(cfg, key)


def reason(cfg, key):
    if why := OPERATORS[key].reason(cfg):
        return why
    if key == "nvfp4_backward" and not cfg["runtime"].get("nvfp4_backward"):
        return "disabled"
    if key in ("lora_forward", "lora_backward", "lokr_mix", "lokr_projection", "ffn_gate"):
        if cfg.get("training", {}).get("adapter_precision") == "fp32":
            return "adapter_precision"
        opts = cfg.get(cfg.get("components", {}).get("adapter", "lora"), {})
        if opts.get("rank_dropout") or opts.get("module_dropout"):
            return "dropout"
    if key in ("lokr_mix", "lokr_projection"):
        opts = cfg.get("lokr", {})
        if uses_dropout(opts):
            return "dropout"
        if opts.get("factor", 0) not in (0, 8):
            return "factor"
        rank = opts.get("rank", 16)
        if rank % 16 or rank > 2048:
            return "rank"
    if key in ("lora_backward", "ffn_gate"):
        lokr = cfg.get("components", {}).get("adapter") == "lokr"
        if not allows(cfg, "lokr_projection" if lokr else "lora_forward"):
            return "forward_disabled"
    if key == "ffn_chunks" and cfg["runtime"].get("ffn_chunk_rows") == 0:
        return "disabled"
    return ""


def describe(cfg):
    """Report eligibility separately from measured launches and fallbacks."""
    return {key: reason(cfg, key) or "candidate" for key in OPERATORS}
