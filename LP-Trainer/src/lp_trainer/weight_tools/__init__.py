"""Offline structural inspection. Only adapter names change on export."""

from collections import Counter
from dataclasses import dataclass, field

from ..components.registry import REGISTRY
from ..files import UserError, plain_path, sha256
from .headers import Header, header, rewrite
from .layers import layers
from .reference import identify


@dataclass
class Inspection:
    report: dict
    plans: dict
    info: Header
    projections: dict = field(default_factory=dict)

    def convert(self, path, target, style, digest):
        if not isinstance(style, str) or style not in self.plans:
            raise UserError("请选择可用的命名格式")
        if not digest or digest != self.report["sha256"]:
            raise UserError("权重已变化，请重新检查")
        return rewrite(plain_path(path), target, self.info, self.plans[style], digest)


def _metadata_issues(meta, ref, model, adapter):
    errors, notes = [], []
    if len(model["declarations"]) > 1:
        errors.append("权重内的底模声明彼此冲突，请检查文件来源。")
    if model["basis"] == "family":
        notes.append("层结构由多个版本共用，无法单凭层名和尺寸区分具体版本。")
    elif model["basis"] == "unknown":
        notes.append("没有足够的底模信息。请指定要核对的底模。")
    if ref:
        architecture = ref.model.architecture
        known = {m.architecture for m in REGISTRY.models.values()}
        orig = REGISTRY.models.get(model["declared"])
        if ((orig and orig.architecture != architecture)
                or (meta.get("architecture") in known and meta["architecture"] != architecture)):
            errors.append("文件声明的底模架构与核对目标不同。")
        elif (orig and orig.id != ref.model.id) or (meta.get("architecture") == architecture
                                                   and meta.get("variant", ref.model.variant) != ref.model.variant):
            notes.append("来源和目标版本不同，形状一致也不能保证出图效果。")
    if any(meta.get(k) in REGISTRY.adapters and meta[k] != adapter for k in ("adapter", "network_type")):
        errors.append("文件声明的算法与矩阵结构不一致。")
    revision = meta.get("adapter_revision")
    if revision and adapter in REGISTRY.adapters and revision != str(REGISTRY.adapters[adapter].revision):
        notes.append("适配器版本与本引擎不同，请核对原训练配置。")
    return errors, notes


def _assess(entries, ref):
    rows = []
    mapped = [ref.aliases.get(layer.prefix) if ref else None for layer in entries]
    counts = Counter(mapped)
    plans = {mode: {} for mode in ("engine", "comfy", "unet")}
    for layer, key in zip(entries, mapped, strict=True):
        row = layer.describe()
        issues = row["issues"]
        expected = ref.shapes[key] if key else None
        if key:
            if counts[key] > 1:
                issues.append("多个键映射到同一投影")
            if layer.shape and not layer.matches(expected):
                issues.append("输入或输出维度不匹配")
            elif layer.adapter == "boft" and layer.shape:
                layer.shape = row["shape"] = expected
            for style, plan in plans.items():
                prefix = ref.export[key][style]
                for role, name in layer.keys.items():
                    plan[name] = prefix + "." + role
        elif ref:
            issues.append("目标底模没有该投影")
        matched = bool(key and not issues)
        row.update(name=key, expected=expected, matched=matched,
                   comfy=bool(matched and layer.prefix in ref.comfy))
        rows.append(row)
    return rows, plans


def _engine_matrix(layer, fields):
    # A legal minimum Alpha (1e-6) rounds down slightly when stored as F32.
    if layer.adapter == "boft":
        return bool(layer.shape and layer.alpha_dtype in ("F32", "F64") and layer.alpha is not None
                    and (layer.alpha == 0 or 1e-6 * (1 - 1e-7) <= layer.alpha <= fields["constraint"].maximum))
    if (layer.alpha_dtype not in ("F32", "F64") or layer.alpha is None
            or not 1e-6 * (1 - 1e-7) <= layer.alpha <= fields["alpha"].maximum or not layer.shape):
        return False
    if layer.adapter in ("lora", "loha"):
        return layer.rank is not None and layer.rank <= min(fields["rank"].maximum, *layer.shape)
    if layer.adapter == "lokr":
        if not layer.factor or layer.factor < 2:
            return False
        if layer.rank and layer.rank > min(layer.shape) // layer.factor:
            return False
        if not layer.rank and layer.alpha != 1:
            return False
    return True


def _engine_metadata(meta, ref, adapter):
    if not ref or (ref.model.id, adapter) not in REGISTRY.matrix:
        return False
    expected = {"architecture": ref.model.architecture, "adapter": adapter, "network_type": adapter,
                "adapter_revision": str(REGISTRY.adapters[adapter].revision)}
    return all(meta.get(key, value) == value for key, value in expected.items())


def inspect_adapter(path, target="", *, transformer=None, verified_digest=None, hash_values=True):
    path = plain_path(path)
    info = header(path)
    entries, unmatched = layers(path, info)
    ref, model = identify(entries, info.metadata, target, transformer)
    algorithms = {layer.adapter for layer in entries}
    adapter = next(iter(algorithms)) if len(algorithms) == 1 else "mixed" if entries else "unknown"
    errors, notes = _metadata_issues(info.metadata, ref, model, adapter)
    if not entries:
        errors.append("没有识别到支持的微调权重投影。")
    if unmatched:
        errors.append(f"存在 {len(unmatched)} 个未支持的张量，已禁用转换以免丢失内容。")
    if adapter == "mixed":
        errors.append("文件含混合适配器或不一致的键名。")
    rows, all_plans = _assess(entries, ref)
    invalid = sum(bool(row["issues"]) for row in rows)
    if invalid:
        errors.append(f"{invalid} 个投影需要检查，详见下方结构。")
    matched = sum(row["matched"] for row in rows)
    dora = sum("dora_scale" in layer.keys for layer in entries)
    if "lp_dora" in info.metadata and (info.metadata["lp_dora"] not in ("comfy_base", "direction") or not dora):
        errors.append("DoRA 幅度类型未知或缺少对应张量。")
    compatible = bool(entries and matched == len(entries) and not errors)
    if dora and dora != len(entries):
        notes.append("部分投影带 DoRA 幅度，允许本地采样，不能用于整组统一的权重初始化。")
    comfy = sum(row["comfy"] for row in rows)
    fields = REGISTRY.adapters[adapter].fields() if adapter in REGISTRY.adapters else {}
    engine = bool(fields) and dora in (0, len(entries)) and all(_engine_matrix(layer, fields) for layer in entries)
    native = _engine_metadata(info.metadata, ref, adapter)
    if any("alpha" not in layer.keys for layer in entries):
        notes.append("部分层没有 Alpha。保留原文件的缺省行为，不能直接用作引擎的初始化权重。")
    elif compatible and not engine:
        notes.append("部分投影参数不符合本引擎的初始化约定。")
    if compatible and not native:
        notes.append("底模或算法声明不符合引擎初始化要求。转换层名会保留原始元数据。")
    if compatible and comfy < len(rows):
        notes.append("部分层名不符合内置 ComfyUI 映射，可检查转换选项。")
    plans = {}
    changed = {}
    if compatible:
        for mode, plan in all_plans.items():
            if mode == "engine" and not (engine and native):
                continue
            if (set(plan) != set(info.tensors) or len(set(plan.values())) != len(plan)
                    or any(plan == prior for prior in plans.values())):
                continue
            count = sum(a != b for a, b in plan.items())
            if count:
                plans[mode] = plan
                changed[mode] = count
    digest = verified_digest or (sha256(path) if hash_values and entries and not unmatched else "")
    meta = info.metadata
    status = ("unknown" if not ref or not entries else "incompatible" if errors
              else "review" if notes else "match")
    report = dict(filename=path.name, bytes=info.size, sha256=digest, adapter=adapter, model=model,
                  status=status, compatible=compatible, errors=errors, notes=notes, layers=rows,
                  tensors=len(info.tensors), matched=matched, comfy=comfy, conversions=changed,
                  unknown_count=len(unmatched), unknown_keys=unmatched[:12],
                  metadata={k: meta[k][:256] for k in ("base_model", "architecture", "variant", "adapter",
                            "adapter_revision", "lp_trainer_version", "ema", "step", "lp_dora", "ss_base_model_version",
                            "ss_network_module", "ss_network_dim", "ss_network_alpha") if k in meta})
    if dora:
        report["dora"] = dora
    projections = {row["name"]: layer for row, layer in zip(rows, entries, strict=True)} if compatible else {}
    return Inspection(report, plans, info, projections)
