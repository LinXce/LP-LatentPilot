"""Validate reusable settings without importing a model, scanning a tree or granting new roots."""

import math
from pathlib import Path

from lp_trainer import config
from lp_trainer.components.registry import REGISTRY
from lp_trainer.data.samples import count_pairs
from lp_trainer.models.scope import limited_to

from .catalog import BASE, DATA_FIELDS, MODEL_PATHS
from .compiler import compile_branch
from .errors import Problem, require
from .graph import identifier
from .graph_limits import within_graph_limits
from .modules import ACCELERATION
from .presets import bundle_settings, preset_info
from .resources import authorized, path_role

DATA_PATH = "data.directory"
MASK_PATH = "data.mask_directory"
DATA_PATHS = (DATA_PATH, MASK_PATH)
ADAPTER_ROLES = ("restore", "output", "models")


def resolve_path(roots, key, ref):
    require(key in (*MODEL_PATHS, *DATA_PATHS), "不支持此路径用途")
    try:
        path = roots.resolve(ref, path_role(key))
        if key in (*DATA_PATHS, "model.root", "model.tokenizer", "model.search_dirs"):
            require(path.is_dir(), "此项需要目录")
        else:
            require(path.is_dir() or (path.is_file() and path.suffix.lower() == ".safetensors"),
                    "请指定目录或 safetensors 权重")
        return path
    except (OSError, ValueError) as exc:
        raise Problem(str(exc), field=key, code="resource") from exc


def reference(roots, key, path):
    if key == "resume.weights" and isinstance(path, str):
        # Resolve a pasted local sampling path, without registering or copying its directory.
        ref = roots.reference(path.strip(), ADAPTER_ROLES)
        file = roots.resolve(ref, ADAPTER_ROLES)
        require(file.is_file() and file.suffix.lower() == ".safetensors", "请选择 .safetensors 权重文件")
        return ref
    require(key in (*MODEL_PATHS, *DATA_PATHS) and isinstance(path, str), "请指定模型或数据集的路径")
    ref = roots.reference(path.strip(), path_role(key))
    resolve_path(roots, key, ref)
    return ref


def _model(roots, payload, bindings=None):
    base = payload.get(BASE)
    require(isinstance(base, str) and any(pair[0] == base for pair in REGISTRY.matrix), "请选择底模类型")
    require(payload.keys() <= {BASE, *MODEL_PATHS}, "模型库只保存底模类型和本机模型路径")
    count = 0
    for key, value in payload.items():
        if key == BASE:
            continue
        if key == "model.search_dirs":
            require(isinstance(value, list) and len(value) <= 256, "搜索目录需要列表，最多 256 项", field=key)
            paths = [resolve_path(roots, key, ref) for ref in value]
            require(len(set(paths)) == len(paths), "附加搜索目录重复", field=key)
            if bindings is not None:
                bindings[key] = tuple(paths)
            count += len(paths)
        else:
            path = resolve_path(roots, key, value)
            if bindings is not None:
                bindings[key] = path
            count += 1
    require(count, "请至少绑定一个本机模型目录或分件")
    return {"base_model": base, "paths": count}


def _subset(roots, payload):
    require(payload.keys() <= DATA_FIELDS, "数据集库只接受「数据集」节点的参数")
    folder = resolve_path(roots, DATA_PATH, payload.get(DATA_PATH))
    subset = {}
    for key in DATA_FIELDS:
        field = config.COMMON_FIELDS[key]
        subset[key[5:]] = config.parse_value(key, field, payload.get(key, field.default))
    config.validate_caption(subset)
    subset["directory"] = str(folder)
    if MASK_PATH in payload:
        masks = resolve_path(roots, MASK_PATH, payload[MASK_PATH])
        require(not (folder.is_relative_to(masks) or masks.is_relative_to(folder)),
                "独立蒙版目录和图片目录不能重叠", field=MASK_PATH)
        subset["mask_directory"] = str(masks)
    config.validate_regions(subset)
    return subset


def _workflow(w):
    # Drafts may have missing inputs, unbound refs and future node types. They
    # are inert until the normal preview/submission path validates a branch.
    nodes, edges = w.get("nodes"), w.get("edges")
    require(type(w.get("format")) is int and w["format"] == 1 and identifier(w.get("id"))
            and type(w.get("revision")) is int and abs(w["revision"]) < 2**53
            and isinstance(w.get("name"), str) and isinstance(w.get("target"), str)
            and within_graph_limits(nodes, edges), "工作流格式或大小不正确")
    ids, links = set(), set()
    for node in nodes:
        require(isinstance(node, dict) and identifier(node.get("id")) and node["id"] not in ids
                and identifier(node.get("kind")) and type(node.get("version")) is int
                and isinstance(node.get("params"), dict)
                and all(type(node.get(k)) in (int, float) and abs(node[k]) < 1e7 and math.isfinite(node[k])
                        for k in ("x", "y")), "工作流节点格式不正确")
        # Canvas-only metadata. Keep it alongside coordinates, never in params.
        if "acceleration" in node:
            require(node["kind"] == "runtime" and node["acceleration"] in ACCELERATION, "无效的训练加速策略")
        if "bundle" in node:
            bundle_settings(node)
        scale = node.get("card_scale", 1)
        rows = node.get("card_rows", "all")
        minimum_width = 252 if node["kind"] == "train" else 220
        width = node.get("card_width", minimum_width)
        require(type(scale) in (int, float) and 0.65 <= scale <= 2,
                "节点缩放比例应在 65% 到 200% 之间")
        require(type(width) is int and minimum_width <= width <= 640,
                f"节点宽度应在 {minimum_width} 到 640 之间")
        require(rows == "all" or (type(rows) is int and 0 < rows < 2**53),
                "节点详细设置行数应为正整数或 all")
        ids.add(node["id"])
    for edge in edges:
        require(isinstance(edge, dict), "工作流连线格式不正确")
        link = tuple(edge.get(k) for k in ("source", "target", "port", "out"))
        require(all(map(identifier, link)) and link[0] in ids and link[1] in ids and link not in links,
                "工作流连线引用已丢失或重复")
        links.add(link)
    return {"nodes": len(nodes), "edges": len(edges), "targets": sum(n["kind"] == "train" for n in nodes)}


def validate(roots, kind, payload, *, bindings=None):
    require(isinstance(payload, dict), "条目内容无效")
    if kind == "workflow":
        return _workflow(payload)
    if kind == "preset":
        return preset_info(payload, _workflow(payload))
    if kind == "model":
        return _model(roots, payload, bindings)
    require(kind == "dataset", "不支持的资源类型")
    subset = _subset(roots, payload)
    if bindings is not None:
        bindings[DATA_PATH] = Path(subset["directory"])
        if subset["mask_directory"]:
            bindings[MASK_PATH] = Path(subset["mask_directory"])
    return {k: subset[k] for k in ("caption_format", "recursive", "repeats", "validation_only")}


def model_config(roots, payload):
    require(isinstance(payload, dict), "请选择本机模型路径组")
    _model(roots, payload)
    node = dict(id="model", kind="model", version=1, params={**payload, "model.offline": True})
    return compile_branch(roots, {"format": 1, "nodes": [node], "edges": []}, "model", "model").cfg


def inspect(roots, kind, payload):
    """User-triggered local inventory. No HTTP, image decoding or weight hashing."""
    require(isinstance(payload, dict), "条目内容无效")
    if kind == "dataset":
        subset = _subset(roots, payload)
        images = count_pairs(subset)
        return {"images": images, "caption_format": subset["caption_format"],
                "examples": images * subset["repeats"], "validation_only": subset["validation_only"]}
    require(kind == "model", "仅支持检查模型和数据目录")
    cfg = model_config(roots, payload)
    with limited_to(authorized(roots)):
        plan = REGISTRY.resolve(cfg).model.plan(cfg["model"])
        summary = plan.summary()
    found = {
        k: [str(path) for path, origin in zip(paths, summary["origins"][k], strict=True) if origin != "pending"]
        for k, paths in plan.sources.items()
    }
    return {"parts": {k: len(v) for k, v in found.items()}, "missing": sorted(plan.missing),
            "files": found, "missing_bytes": summary["download_bytes"]}
