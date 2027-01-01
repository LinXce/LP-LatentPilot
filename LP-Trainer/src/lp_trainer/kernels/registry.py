"""One immutable capability table, no CUDA probes while editing a workflow.

A candidate is permission to try an implementation. The worker still has to
validate the actual tensors, workspace and numerical contract on that device.
"""
from dataclasses import dataclass
from types import MappingProxyType

from ..components.adapters.base import uses_dropout
from ..models.formats import FP8_FORMATS
from .hardware import filter_candidates


@dataclass(frozen=True)
class Operator:
    title: str
    modes: tuple = ("fast_int8", "fast_bf16")
    models: tuple = ()
    adapters: tuple = ()
    optimizer: str = ""
    switch: str = ""
    # These standard accelerated implementations predate kernel_mode. Preserve
    # their defaults in older graphs, including graphs using legacy fusion.
    independent: bool = False

    def reason(self, cfg):
        runtime = cfg["runtime"]
        components = cfg.get("components", {})
        if runtime.get("device", "cuda") != "cuda":
            return "cpu"
        if runtime.get("compute_mode", "deterministic") not in self.modes:
            return "mode"
        if not self.independent and runtime.get("kernel_mode", "auto") == "legacy":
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
    "adamw_update": Operator("AdamW 融合更新", optimizer="adamw", switch="adamw_update", independent=True),
    "attention": Operator("注意力后端"),
    "weight_prefetch": Operator("权重预取", switch="weight_prefetch"),
    "norm_rope": Operator("Q/K 归一化与旋转", models=(*MOSS, "anima"), switch="norm_rope"),
    "int8_gemm": Operator("INT8 矩阵乘法与反量化", modes=INT8, switch="int8_gemm"),
    "moss_int8_split": Operator("MOSS 高值通道分离", modes=INT8, models=("moss_image_base",),
                                adapters=("lora",), switch="moss_int8_split"),
    "nvfp4_backward": Operator("NVFP4 冻结层反向", modes=INT8, models=MOSS, switch="nvfp4_backward"),
    "int8_decode": Operator("INT8 向量反量化", modes=INT8, switch="int8_decode"),
    "convrot": Operator("ConvRot 旋转融合", modes=INT8, switch="convrot"),
    "fp8_decode": Operator("FP8 权重解码", modes=("fast_bf16",), switch="fp8_decode", independent=True),
    "nvfp4_decode": Operator("NVFP4 底模解码", modes=("fast_bf16",), independent=True),
    "nvfp4_forward": Operator("NVFP4 补偿前向", modes=("fast_bf16",), switch="nvfp4_forward"),
    "fp8_gemm": Operator("FP8 矩阵乘法", modes=("fast_bf16",), switch="fp8_gemm"),
    "grouped_gemm": Operator("分组 INT8 矩阵乘法", modes=("fast_bf16",), switch="grouped_gemm"),
    "lora_down": Operator("LoRA 下投影", modes=INT8, models=MOSS, adapters=("lora",), switch="lora_down"),
    "moss_input": Operator("MOSS 输入融合", modes=INT8, models=MOSS, switch="moss_input_fusion"),
    "lokr_mix": Operator("LoKr 因子混合", models=MOSS, adapters=("lokr",), switch="lokr_mix"),
    "lokr_projection": Operator("LoKr 残差融合", models=MOSS, modes=INT8, adapters=("lokr",), switch="lokr_projection"),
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
    if (key in ("lora_forward", "lora_backward", "lora_down", "ffn_gate", "moss_int8_split")
            and cfg.get("lora", {}).get("dora")):
        return "dora"
    if key in ("nvfp4_backward", "nvfp4_forward", "moss_int8_split") and not cfg["runtime"].get(key):
        return "disabled"
    if key in ("fp8_gemm", "grouped_gemm") and cfg["runtime"].get(key) not in ("forward", "full"):
        return "disabled"
    if key == "lora_down":
        if cfg["runtime"].get("lora_down", "legacy") == "legacy":
            return "disabled"
        if uses_dropout(cfg.get("lora", {})):
            return "dropout"
        if not allows(cfg, "lora_forward"):
            return "forward_disabled"
    if key == "moss_input":
        if not cfg["runtime"].get("moss_input_fusion"):
            return "disabled"
        if cfg["runtime"].get("kernel_mode") != "experimental" or cfg.get("lora", {}).get("mod_rank"):
            return "mode"
    if key in ("lora_forward", "lora_backward", "lokr_mix", "lokr_projection", "ffn_gate"):
        if cfg.get("training", {}).get("adapter_precision") == "fp32":
            return "adapter_precision"
        opts = cfg.get(cfg.get("components", {}).get("adapter", "lora"), {})
        if opts.get("rank_dropout") or opts.get("module_dropout"):
            return "dropout"
    if key in ("lokr_mix", "lokr_projection"):
        if key == "lokr_projection" and not allows(cfg, "int8_gemm"):
            return "disabled"
        opts = cfg.get("lokr", {})
        if uses_dropout(opts):
            return "dropout"
        if opts.get("factor", 0) not in (0, 8, 16):
            return "factor"
        rank = opts.get("rank", 16)
        if rank % 16 or not 0 <= rank <= 2048:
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


def has_nvfp4(transformer, runtime=None):
    from ..models.projection_storage import DENSE_LABELS

    on_load = (runtime or {}).get("base_storage") == "nvfp4"
    if counts := transformer.get("projection_formats"):
        return bool(counts.get("NVFP4")) or (on_load and any(counts.get(k) for k in DENSE_LABELS.values()))
    return on_load or any(p.get("format") == "nvfp4" for p in (transformer.get("quantization") or {}).values())


def has_grouped(transformer):
    from ..models.grouped import BITS
    from ..models.projection_storage import PACKED_LABELS

    if counts := transformer.get("projection_formats"):
        return any(counts.get(PACKED_LABELS[fmt] + suffix) for fmt in BITS for suffix in (" ConvRot", ""))
    return any(q.get("format") in BITS for q in (transformer.get("quantization") or {}).values())


def has_fp8(runtime, transformer):
    """Weight storage only compresses dense projections. Packed ones always keep their format."""
    from ..models.projection_storage import DENSE_LABELS, PACKED_LABELS

    counts = transformer.get("projection_formats")
    if counts:
        packed = any(counts.get(PACKED_LABELS[fmt]) for fmt in FP8_FORMATS)
        dense = any(counts.get(label) for label in DENSE_LABELS.values())
    else:
        packed = any(p.get("format") in FP8_FORMATS for p in (transformer.get("quantization") or {}).values())
        dense = True
    return packed or (dense and runtime.get("base_storage") == "fp8")


def _weight_candidates(states, runtime, transformer, resources):
    """Narrow candidates only when the verified tensor header is available."""
    from ..models.formats import CONVROT_WIDTHS

    keys = [key for key in ("fp8_decode", "fp8_gemm") if states[key] == "candidate"]
    if keys and ("projection_formats" in transformer or transformer.get("quantization") is not None):
        if not has_fp8(runtime, transformer):
            for key in keys:
                states[key] = "no_fp8"
    layouts = transformer.get("quantization")
    if states["grouped_gemm"] == "candidate" and (layouts is not None or "projection_formats" in transformer):
        if not has_grouped(transformer):
            states["grouped_gemm"] = "no_grouped"
    if has_nvfp4(transformer, runtime):
        from ..models.projection_storage import after_loading

        formats, _, _ = after_loading(transformer.get("projection_formats") or {}, runtime.get("base_storage"))
        complete = (resources.get("nvfp4_window") if "nvfp4_projections" in resources else
                    set(formats) == {"NVFP4"})
        if states["weight_prefetch"] == "candidate" and (not complete or runtime.get("low_vram")):
            states["weight_prefetch"] = "packed_prefetch"
    elif layouts is not None or "projection_formats" in transformer:
        for key in ("nvfp4_decode", "nvfp4_forward"):
            if states[key] == "candidate":
                states[key] = "no_nvfp4"
    if layouts is None:
        return
    if states["convrot"] == "candidate":
        rotated = [p for p in layouts.values() if p.get("format") == "int8_tensorwise" and p.get("rotation")]
        if not rotated:
            states["convrot"] = "unrotated"
        elif not any(p["rotation"] == 256 and p["shape"][-1] in CONVROT_WIDTHS for p in rotated):
            states["convrot"] = "unsupported"


def candidates(cfg, transformer=None, resources=None, *, capability=None):
    """Apply whole-run dependencies after basic eligibility. No I/O or CUDA probes."""
    from .ffn import chunk_limit

    states = describe(cfg)
    runtime = cfg["runtime"]
    if transformer:
        _weight_candidates(states, runtime, transformer, resources or {})
    chunks = chunk_limit(cfg)
    # The same microbatch bound controls the worker's choice between retaining
    # gates and splitting the FFN. A configured limit alone does not force a split.
    rows = (resources or {}).get("microbatch_token_rows")
    if states["ffn_chunks"] == "candidate":
        if chunks and rows is not None and rows <= chunks:
            states["ffn_chunks"] = "within_limit"
        elif not cfg["training"].get("gradient_checkpointing"):
            states["ffn_chunks"] = "checkpointing"
        elif uses_dropout(cfg.get("lora", {})):
            states["ffn_chunks"] = "dropout"
        elif not chunks:
            states["ffn_chunks"] = "no_chunks"
    if states["ffn_gate"] == "candidate":
        from ..components.moss_image.lokr_cache import cache_factor

        method = cfg.get("components", {}).get("adapter", "lora")
        opts = cfg.get(method, {})
        if uses_dropout(opts):
            states["ffn_gate"] = "dropout"
        elif method == "lokr" and not cache_factor(opts.get("factor", 0), opts.get("rank", 16)):
            states["ffn_gate"] = "cache_shape"
        elif method == "lokr" and (opts.get("projections") or opts.get("targets", "all") not in ("all", "ffn")):
            states["ffn_gate"] = "targets"
        elif chunks and rows is not None and rows > chunks:
            states["ffn_gate"] = "chunked"
        elif not cfg["training"].get("gradient_checkpointing"):
            states["ffn_gate"] = "checkpointing"
        elif runtime.get("activation_offload") or runtime.get("low_vram") or not runtime.get("activation_cache_mib", -1):
            states["ffn_gate"] = "cache"
    if states["lokr_projection"] == "disabled" and runtime.get("lokr_projection", "auto") == "auto":
        states["lokr_projection"] = "gemm_disabled"
    return filter_candidates(states, runtime, capability)
