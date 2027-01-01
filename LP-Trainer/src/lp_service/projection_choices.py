"""Source-aware, narrow edits shared by preflight and the on-demand suggestion screen."""

from lp_trainer.kernels.registry import has_fp8, has_grouped, has_nvfp4
from lp_trainer.models.projection_storage import DENSE_LABELS

from .bindings import field_node
from .errors import Problem

_INTEGER = {"INT8", "INT8 ConvRot"}


def adjustment(formats, runtime, strategy):
    """Only offer a fix for an incompatible request, never tune a working graph."""
    if not formats:
        return None
    if runtime.get("compute_mode") != "fast_int8":
        source = dict(projection_formats=formats)
        changes, reasons = {}, []
        if runtime.get("grouped_gemm", "off") != "off" and not has_grouped(source):
            changes["runtime.grouped_gemm"] = "off"
            reasons.append("所选主干没有 W4A8 或 W6A8 投影，可关闭分组 INT8 矩阵乘法。")
        if runtime.get("fp8_gemm", "off") != "off" and not has_fp8(runtime, source):
            changes["runtime.fp8_gemm"] = "off"
            reasons.append("当前设置下主干没有 FP8 投影，可关闭 FP8 矩阵乘法。")
        if runtime.get("nvfp4_forward") and not has_nvfp4(source, runtime):
            changes["runtime.nvfp4_forward"] = False
            reasons.append("所选主干没有 NVFP4 投影，可关闭 NVFP4 补偿前向。")
        if changes:
            return dict(message="".join(reasons), values=changes)
        return None
    dense = set(formats).intersection(DENSE_LABELS.values())
    other = set(formats).difference(dense, _INTEGER)
    storage = runtime.get("base_storage", "native")
    split = "INT8 ConvRot" in formats and runtime.get("moss_int8_split")
    changes = {}
    reasons = []
    if other:
        reasons.append("主干包含 " + "、".join(sorted(other)) + " 投影，INT8 加速无法读取。可保留权重编码，改用 BF16 加速。")
        changes["runtime.compute_mode"] = "fast_bf16"
        # Respect storage for the unencoded part of a mixed source.
        if not dense and storage != "native":
            changes["runtime.base_storage"] = "native"
    else:
        if dense and storage != "int8":
            labels = "、".join(sorted(dense))
            if strategy == "precision" or storage != "native":
                reasons.append(f"主干包含 {labels} 投影，当前存储方式与 INT8 加速不匹配。可保留存储方式，改用 BF16 加速。")
                changes["runtime.compute_mode"] = "fast_bf16"
            else:
                reasons.append(f"主干包含 {labels} 投影。使用 INT8 加速需在加载时将浮点投影按行量化为 INT8，原文件保持不变。")
                changes["runtime.base_storage"] = "int8"
        if split and "runtime.compute_mode" not in changes:
            reasons.append("ConvRot 已旋转投影通道，原始高值通道位置不再适用。可关闭高值通道分离。")
            changes["runtime.moss_int8_split"] = False
    if changes:
        return dict(message="".join(reasons), values=changes)
    return None


def validate_projection_headers(comp, parts):
    runtime = comp.cfg["runtime"]
    hosts = comp.branch.groups["runtime"]
    if not hosts:
        return
    source = parts.get("transformer", {}).get("projection_formats", {})
    fix = adjustment(source, runtime, hosts[0].get("acceleration"))
    if fix:
        key = next(iter(fix["values"]))
        owner = comp.sources.get(key) or field_node(comp.branch, hosts[0], key)
        error = Problem(fix["message"], code="projection_conflict", node=owner, field=key)
        if not comp.branch.groups["state"]:
            error.info["adjustment"] = fix["values"]
        raise error
