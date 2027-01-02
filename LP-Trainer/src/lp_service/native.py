"""Lossless translation of one native TOML configuration to a connected branch."""

import tomllib
import uuid
from pathlib import Path

from lp_trainer.components.registry import REGISTRY
from lp_trainer.config import fields_for, parse_value
from lp_trainer.data import arrangement
from lp_trainer.data.size import active_size
from lp_trainer.phases import field_name, validate_stages

from .catalog import MODULES, NODES, SINKS, SPECIAL, SUBSET, catalog, field_object
from .errors import require
from .graph_limits import MAX_NODES
from .resources import path_role, required_at_binding

POSITIONS = {
    "model": (0, 0),
    "adapter": (334, 0),
    "new_lora": (334, -50),
    "layer_group": (0, -248),
    "subset": (0, 242),
    "slider": (0, 242),
    "dataset": (334, 242),
    "output": (1078, 80),
    "train": (708, 80),
    "optimizer": (0, 716),
    "runtime": (332, 716),
    "checkpoint": (1078, 356),
    "sample": (1078, 682),
    "prompts": (706, 746),
    "weights": (334, 462),
    "state": (334, 462),
}
DEST = {"model": "adapter", "subset": "dataset", "slider": "dataset", "dataset": "train", "adapter": "train",
        "layer_group": "adapter", "prompts": "sample"}


def _ref(roots, key, value, base):
    require(isinstance(value, str) and value.strip() and "\0" not in value, f"{key} 路径无效", field=key)
    p = Path(value)
    if not p.is_absolute():
        require(base and not p.anchor, f"{key} 使用相对路径，请先绑定原配置所在目录", field=key)
        p = base / p
    return roots.reference(
        p, path_role(key), exists=required_at_binding(key)
    )


def _split(raw, base, roots, fields):
    grouped = {}
    defaults = {}
    explicit = raw.get("data", {}).get("subsets", [])
    require(isinstance(explicit, list), "data.subsets 必须是列表")
    for section, options in raw.items():
        if section in SPECIAL:
            continue
        require(isinstance(options, dict), f"无效的配置段 {section}")
        for sub, value in options.items():
            key = section + "." + sub
            require(key in fields and fields[key]["owner"] != "data_stage", f"不支持的配置项 {key}", field=key)
            spec = fields[key]
            if key in ("data.subsets", "data.stages", "lora.groups", "training.stages", "training.stage_optimizer"):
                continue
            require(
                key != "output.directory",
                "请将 output.directory 改为 output.parent，画布为每次任务创建新目录",
            )
            value = parse_value(key, field_object(spec), value)
            if key == "training.extra_steps" and not value:
                continue
            if spec["path"]:
                value = _ref(roots, key, value, base)
            if key == "model.search_dirs":
                value = [_ref(roots, key, s, base) for s in value]
            if explicit and spec["owner"] == "subset":
                require(key != "data.directory", "不能同时指定 data.directory 与 subsets")
                defaults[key] = value
            else:
                grouped.setdefault(spec["owner"], {})[key] = value
    subsets = []
    for entry in explicit:
        require(
            isinstance(entry, dict) and entry.get("directory") and set(entry) <= SUBSET,
            "缺少图片目录或含有不支持的数据集设置",
        )
        params = {**defaults}
        for key, val in entry.items():
            key = "data." + key
            value = parse_value(key, field_object(fields[key]), val)
            params[key] = _ref(roots, key, value, base) if fields[key]["path"] else value
        subsets.append(params)
    return grouped, subsets, defaults


def import_native(roots, content, base_ref=None):
    require(isinstance(content, str) and len(content) <= 512_000, "TOML 文件过大或内容有误")
    base = roots.resolve(base_ref, ["imports"]) if base_ref else None
    if base:
        require(base.is_dir(), "请选择配置所在目录")
    raw = tomllib.loads(content.removeprefix("\ufeff"))
    require(type(raw.get("schema_version")) is int and raw["schema_version"] == 1, "需要 schema_version = 1")
    require(isinstance(raw.get("data", {}), dict), "data 配置段无效")
    model = raw.get("model", {})
    require(isinstance(model, dict), "model 配置段无效")
    for key in ("root", "transformer"):
        if key in model:
            _ref(roots, "model." + key, model[key], base)
    selected = REGISTRY.resolve(raw, base=base or roots.home)
    fields = catalog(selected.model.id, selected.adapter.id)["fields"]
    grouped, subsets, defaults = _split(raw, base, roots, fields)
    training = raw.get("training", {})
    phases = training.get("stages", [])
    require(isinstance(phases, list), "training.stages 需要阶段列表")
    stage_default = parse_value("training.stage_optimizer", field_object(fields["training.stage_optimizer"]),
                                training.get("stage_optimizer", "restart"))
    require(phases or stage_default == "restart", "training.stage_optimizer 需要设置 training.stages")
    if phases:
        require("max_steps" not in training and not training.get("max_epochs"),
                "使用训练阶段时，请移除全局训练时长")
        phases = validate_stages(phases, selected, fields_for(selected))
    sample = grouped.get("sample", {})
    if sample.get("sample.prompts"):
        grouped["prompts"] = {k: sample.pop(k) for k in MODULES["prompts"].fields if k in sample}
    elif sample:
        # Resolved v1 TOML may include a whole inactive [sample] section.
        # An explicit empty inline list preserves that state without inventing a prompt.
        sample.setdefault("sample.prompts", [])
    active_size(grouped.get("dataset", {}))
    groups = raw.get("lora", {}).get("groups", [])
    require(isinstance(groups, list), "lora.groups 必须是列表")
    if groups:
        from lp_trainer.components.projection_policy import validate_groups
        layout = selected.model.projection_schema()
        require(layout, "该底模不支持训练分组")
        validate_groups(raw["lora"], layout["depth"], layout["targets"])
    require(not ("state" in grouped and "weights" in grouped), "两种恢复来源不能同时使用")
    grouped.setdefault("model", {})["components.base_model"] = selected.model.id
    grouped.setdefault("adapter", {})["components.adapter"] = selected.adapter.id
    for key in ("dataset", "train", "output"):
        grouped.setdefault(key, {})
    if "slider" in grouped and grouped["slider"] == {"data.slider_mode": "off"}:
        del grouped["slider"]
    require("slider" not in grouped or not (subsets or "subset" in grouped),
            "Slider LoRA 与普通数据集不能同时使用")
    items = [] if "slider" in grouped else subsets or [grouped.pop("subset", {})]
    require(len(items) <= 950 and len(items) + len(groups) + len(grouped) + len(phases) <= MAX_NODES,
            "数据集节点、分组或阶段过多")
    blocks, edges = [], []

    def place(kind, params, key, offset=0):
        x, y = POSITIONS[kind]
        spec = NODES[kind]
        block = dict(id=key, kind=kind, version=spec["version"], params=params, x=x, y=y + offset)
        blocks.append(block)
        if kind in SINKS:
            edges.append(dict(source="train", target=key, port=kind, out=kind))
        elif kind != "train":
            out = spec["outputs"][0]["id"]
            port = "initial" if kind in ("state", "weights") else out
            edges.append(dict(source=key, target=DEST.get(kind, "train"), port=port, out=out))
        return block

    for kind, params in grouped.items():
        offset = max(0, len(items) - 2) * 238 if kind in ("optimizer", "runtime", "sample", "prompts") else 0
        if groups and kind == "adapter":
            for k in ("components.adapter", "lora.blocks", "lora.targets", "lora.projections"):
                params.pop(k, None)
            block = place("new_lora", params, kind, offset)
        else:
            block = place(kind, params, kind, offset)
        if kind == "dataset" and subsets:
            block.update(
                subset_list=True,
                subset_defaults=defaults,
                subset_keys={f"set{i}": list(item) for i, item in enumerate(raw["data"]["subsets"])},
            )
    for i, item in enumerate(items):
        place("subset", item, f"set{i}", 238 * i)
    for i, group in enumerate(groups):
        params = {("training." if key == "learning_rate" else "lora.") + key: value
                  for key, value in group.items()}
        place("layer_group", params, f"group{i}", -248 * i)
    if phases:
        for node in blocks:
            if node["x"] >= 700:
                node["x"] += 306 * len(phases)
        sink = next(e for e in edges if e["port"] == "adapted")
        for i, row in enumerate(phases, 1):
            name = f"phase{i}"
            params = {field_name(k, selected.adapter.id): v for k, v in row.items()}
            if stage_default != "restart":
                params.setdefault("training.stage_optimizer", stage_default)
            blocks.append(dict(id=name, kind="train_stage", version=NODES["train_stage"]["version"],
                               params=params, x=690 + 306 * (i - 1), y=0))
            edges.append(dict(sink, target=name))
            sink["source"] = name
    windows = raw.get("data", {}).get("stages", [])
    require(isinstance(windows, list), "data.stages 需要阶段列表")
    if windows:
        require(items and "slider" not in grouped, "数据集排布不能与 Slider LoRA 混用")
        _restore_schedule(blocks, edges, selected, windows, items, training, phases)
    name = grouped["output"].get("output.name", "导入的训练")
    return dict(
        format=1, id=uuid.uuid4().hex, name=name, target="train", revision=1, nodes=blocks, edges=edges
    )


def _restore_schedule(blocks, edges, selected, windows, items, training, phases):
    """Expand numeric source references into links, never unbound nested paths."""
    template = next(block for block in blocks if block["kind"] == "dataset")
    params = template["params"]
    fields = fields_for(selected)
    settings = {"stages": windows, "subsets": items}
    for key in (active_size(params), "data.buckets", "data.bucket_step"):
        settings[key[5:]] = params.get(key, fields[key].default)
    arrangement.normalize(settings, fields, selected.model.stride)
    arrangement.duration(settings, {"max_epochs": 0, **training, "stages": phases},
                         {"training." + key for key in training})
    require(len(blocks) + 2 * len(windows) <= MAX_NODES, "数据集排布节点过多")
    blocks.remove(template)
    edges[:] = [e for e in edges if e["source"] != "dataset" and e["target"] != "dataset"]
    for block in blocks:
        if block["x"] >= 700:
            block["x"] += 640
        if block["kind"] in ("optimizer", "runtime", "sample", "prompts", "weights", "state"):
            block["y"] += 270 * (len(windows) - 1)
    common = {k: v for k, v in params.items() if k[5:] not in arrangement.PROCESSING}
    for i, row in enumerate(settings["stages"]):
        processor, stage = f"process{i}", f"dataStage{i}"
        geometry = {"data." + k: row[k] for k in arrangement.PROCESSING if k in row}
        blocks.append(dict(id=processor, kind="dataset", version=1, params={**common, **geometry},
                           x=334, y=258 + i * 270))
        for source in row["sources"]:
            edges.append(dict(source=f"set{source - 1}", target=processor, port="subset", out="subset"))
        unit = arrangement.endpoint(row)
        blocks.append(dict(id=stage, kind="data_stage", version=1,
                           params={"data." + unit: row[unit]}, x=650, y=258 + i * 270))
        edges.append(dict(source=processor, target=stage, port="data", out="data"))
        edges.append(dict(source=stage, target="dataSchedule", port="data_stage", out="data_stage"))
    blocks.append(dict(id="dataSchedule", kind="data_schedule", version=1, params={}, x=969, y=258))
    edges.append(dict(source="dataSchedule", target="train", port="data", out="scheduled_data"))
