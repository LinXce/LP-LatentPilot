"""Compile registered nodes to a canonical, engine-validated TOML document."""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import tomli_w

from lp_trainer import config
from lp_trainer.files import UserError, fingerprint
from lp_trainer.optimizer_spec import MUON_DEFAULTS

from . import acceleration
from .bindings import assemble, bind_block, field_node
from .catalog import BASE, has_model_source
from .catalog import field_object as field_object
from .errors import Problem, require
from .graph import Branch


@dataclass
class Compiled:
    cfg: dict
    raw: dict
    native: str
    sources: dict
    branch: Branch
    acceleration: dict | None = None

    @property
    def key(self):
        return fingerprint(
            [
                self.branch.target,
                self.raw,
                [
                    self.branch.index[k]["origin"]
                    for k in self.branch.order
                    if "origin" in self.branch.index[k]
                ],
            ]
        )


def _source_data(branch, roots, config_items, sources):
    if branch.groups["data_schedule"]:
        from .data_schedule import compile_schedule

        return compile_schedule(branch, roots, config_items, sources)
    group = branch.groups["dataset"][0]
    subsets = branch.groups["subset"]
    if slides := branch.groups["slider"]:
        location = dict(node=slides[0]["id"], field="data.slider_mode")
        require(config_items.get("data.slider_mode") in ("paired", "text"),
                "请选择配对图片或文本方向", **location)
        return
    use_list = len(subsets) > 1 or group.get("subset_list") is True
    defaults = group.get("subset_defaults", {}) if use_list else {}
    keys = group.get("subset_keys", {})
    require(isinstance(defaults, dict) and isinstance(keys, dict), "导入的数据集设置无效", node=group["id"])
    allowed = {"data." + k for k in config.SUBSET_FIELDS if k != "directory"}
    require(defaults.keys() <= allowed, "数据集的默认值含非法参数", node=group["id"])
    if defaults:
        config_items.update(
            bind_block(dict(id=group["id"], kind="subset", params=defaults), branch.fields, roots, sources)
        )
    directories = set()
    rows = []
    for i, n in enumerate(subsets):
        origins = {}
        params = assemble(branch, n, roots, origins)
        loc = dict(node=n["id"], field="data.directory")
        folder = params.get("data.directory")
        require(folder and Path(folder).is_dir(), "请在「数据集」中绑定图片目录", **loc)
        require(Path(folder) not in directories, "同一数据集目录不能重复使用", **loc)
        directories.add(Path(folder))
        if not use_list:
            config_items.update(params)
            sources.update(origins)
            continue
        # Imports materialize inherited values on every subset. A later removal
        # means reset to the component default, not to a hidden TOML override.
        for name in defaults.keys() - params.keys():
            params[name] = branch.fields[name]["default"]
        record = {}
        explicit = keys.get(n["id"], [])
        require(isinstance(explicit, list), "数据集的参数记录无效")
        # Keep subset order from the dataset's links. Within one TOML table
        # field order must not depend on how the user added optional inputs.
        for key in sorted(params, key=lambda name: (name != "data.directory", name)):
            value = params[key]
            attr = key.split(".", 1)[1]
            if key not in defaults or value != defaults[key] or attr in explicit:
                record[attr] = value
                sources[f"data.subsets.{i}.{attr}"] = origins.get(key, n["id"])
        rows.append(record)
    if use_list:
        config_items["data.subsets"] = rows
        sources["data.subsets"] = group["id"]


def subset_problem(branch, exc, sources):
    prefix = f"data.subsets.{exc.index}."
    key = sources.get(prefix + "directory")
    who = branch.index[key] if key else branch.groups["subset"][exc.index]
    return Problem(f"数据集 {exc.index + 1} · {exc}",
                   node=field_node(branch, who, exc.field), field=exc.field)


def located(branch, message, sources):
    if match := re.search(r"data\.stages 第 (\d+) 段", message):
        prefix = "data.stages." + str(int(match[1]) - 1)
        for attr in ("bucket_step", "resolutions", "resolution", "megapixels", "buckets", "end_step", "end_epoch"):
            key = "data." + attr
            if key in message and (host := sources.get(f"{prefix}.{attr}")):
                return Problem(message, node=host, field=key)
        node = sources.get(prefix)
        if node:
            return Problem(message, node=node)
    if match := re.search(r"training\.stages 第 (\d+) 段", message):
        node = sources.get("training.stages." + str(int(match[1]) - 1))
        if node:
            return Problem(message, node=node)
    if message.startswith("lora.groups "):
        indices = re.findall(r"第 (\d+) 组", message)
        if indices:
            node = sources.get("lora.groups." + str(int(indices[-1]) - 1))
            if node:
                return Problem(message, node=node)
    names = sorted(branch.fields, key=len, reverse=True)
    key = next((k for k in names if k in message), "")
    if not key:
        key = next(
            (
                k
                for s, k in (
                    ("fixed", "data.fixed_caption"),
                    ("文本标签", "data.caption_format"),
                    ("预热", "training.warmup_steps"),
                    ("保存点", "resume.state"),
                    ("缺件", "model.root"),
                )
                if s in message
            ),
            "",
        )
    blocks = branch.groups.get(branch.fields.get(key, {}).get("owner"))
    who = sources.get(key) or (field_node(branch, blocks[0], key) if blocks else branch.target)
    return Problem(message, node=who, field=key)


def _bind_hosts(branch, roots, sources):
    flat = {}
    if slides := branch.groups.get("slider"):
        require(len(slides) == 1 and not branch.groups["subset"],
                "每个数据集处理节点只接一个 Slider LoRA，请移除其他数据源",
                node=slides[0]["id"], field="data.slider_mode")
    for n in branch.hosts():
        key, kind = n["id"], n["kind"]
        if kind == "subset" or (kind == "dataset" and branch.groups["data_schedule"]):
            # Dataset links determine order and whether to emit a list of subsets.
            continue
        params = assemble(branch, n, roots, sources)
        if kind == "sample" and params.get("sample.enabled", True) and n["params"].get("sample.prompts") != []:
            # A connected prompt node must produce a non-empty list. Old native
            # profiles with prompts=[] and no sampling triggers remain inert.
            require(params.get("sample.prompts"), "请连接「采样提示词」并填写至少一项提示词与尺寸",
                    node=field_node(branch, n, "sample.prompts"), field="sample.prompts", port="prompts")
        if kind in ("state", "weights"):
            field = "resume." + kind
            require(params.get(field), "请先选择恢复来源，不能忽略已连接的起点", node=key, field=field)
            if "origin" in n:
                from .history import verify_origin

                verify_origin(roots, n)
        require(not flat.keys() & params.keys(), "多节点重复写入同一参数", node=key)
        flat.update(params)
    if stages := branch.groups.get("train_stage"):
        # Traversal appends a node after its unique model predecessor. A
        # user's original single-stage duration stays parked in the draft.
        for name in ("training.max_steps", "training.max_epochs"):
            flat.pop(name, None)
            sources.pop(name, None)
        rows = []
        for i, stage in enumerate(stages):
            origins = {}
            settings = assemble(branch, stage, roots, origins)
            rows.append({k.split(".")[1]: settings[k] for k in sorted(settings)})
            sources[f"training.stages.{i}"] = stage["id"]
            for name, origin in origins.items():
                sources[f"training.stages.{i}." + name.split(".")[1]] = origin
        flat["training.stages"] = rows
        sources["training.stages"] = stages[0]["id"]
    flat.update({BASE: branch.model, "components.adapter": branch.method})
    return flat


def _model_defaults(roots, branch, flat):
    require(
        has_model_source(flat),
        "请绑定本地管线或模型目录。空目录也可用于检查缺件",
        node=branch.groups["model"][0]["id"],
        field="model.root",
    )
    if "model.cache_dir" not in flat:
        flat["model.cache_dir"] = str(roots.default_cache("models"))
    if "model.root" in flat:
        return
    choices = flat.get("model.search_dirs", [])
    if choices:
        flat["model.root"] = choices[0]
        return
    # Component precedence is independent of insertion order in the workflow.
    source = next(
        Path(flat[key])
        for key in ("model.transformer", "model.text_encoder", "model.vae", "model.tokenizer")
        if flat.get(key)
    )
    flat["model.root"] = str(source if source.is_dir() else source.parent)


def _training_paths(roots, branch, flat, *, tuning):
    if tuning:
        # A speed probe never reserves an output directory. An ordinary job
        # must still bind its own output and pass the unmodified checks.
        flat.setdefault("output.parent", str(roots.data / "output"))
    if "runtime.cache_dir" not in flat:
        flat["runtime.cache_dir"] = str(roots.default_cache("encoding"))
    output = dict(node=branch.groups["output"][0]["id"], field="output.parent")
    require("output.parent" in flat, "请绑定输出根目录", **output)
    target_path = Path(flat["output.parent"])
    require(not target_path.exists() or target_path.is_dir(), "输出位置必须是目录", **output)


def apply_measurement(roots, comp):
    """A verified local measurement can refine the initial, already validated plan."""
    decision = comp.acceleration
    if not decision or not decision.get("evidence"):
        return
    changes = decision["evidence"]["changes"]
    if any(comp.cfg["runtime"].get(k) != v for k, v in changes.items()):
        raw = {**comp.raw, "runtime": {**comp.raw.get("runtime", {}), **changes}}
        raw["runtime"] = dict(sorted(raw["runtime"].items()))
        native = tomli_w.dumps(raw)
        try:
            cfg = config.parse(tomllib.loads(native), roots.home)
        except (UserError, ValueError, TypeError, OverflowError) as exc:
            raise located(comp.branch, str(exc), comp.sources) from exc
        comp.cfg, comp.raw, comp.native = cfg, raw, native
    acceleration.describe(comp)


def compile_branch(roots, flow, target, scope="train", *, tuning=False):
    branch = Branch(flow, target, scope)
    sources = {}
    flat = _bind_hosts(branch, roots, sources)
    if scope != "model":
        _source_data(branch, roots, flat, sources)
    data_only = scope in ("dataset", "preview") or (scope == "statistics" and not branch.groups["model"])
    if not data_only:
        _model_defaults(roots, branch, flat)
    decision = None
    if scope == "train":
        _training_paths(roots, branch, flat, tuning=tuning)
        decision = acceleration.plan(branch, flat)
        if decision:
            for key, value in decision["changes"].items():
                flat["runtime." + key] = value
                sources["runtime." + key] = decision["node"]
    raw = {"schema_version": 1}
    for key in sorted(flat):
        group, sub = key.split(".")
        raw.setdefault(group, {})[sub] = flat[key]
    try:
        native = tomli_w.dumps(raw)
        cfg = config.parse(
            tomllib.loads(native), roots.home, models_only=scope == "model", data_only=data_only
        )
    except config.SubsetError as exc:
        raise subset_problem(branch, exc, sources) from exc
    except (UserError, ValueError, TypeError, OverflowError) as exc:
        raise located(branch, str(exc), sources) from exc
    if scope == "train":
        # Pin model- and optimizer-specific defaults in portable TOML. Keep
        # the editable graph sparse so each branch retains its own defaults.
        options = cfg["training"]
        pin = {}
        if "training.optimizer" not in flat:
            pin["optimizer"] = options["optimizer"]
            sources["training.optimizer"] = sources.get("resume.state", "default")
        if options["optimizer"] == "muon":
            for key, default in MUON_DEFAULTS.items():
                if "training." + key not in flat and options[key] != default:
                    pin[key] = options[key]
                    sources["training." + key] = sources.get("resume.state", "default")
        if options["optimizer"] == "prodigy" and "training.learning_rate" not in flat:
            pin["learning_rate"] = options["learning_rate"]
            sources["training.learning_rate"] = "default"
        if pin:
            raw["training"] = dict(sorted((raw.get("training", {}) | pin).items()))
            native = tomli_w.dumps(raw)
    result = Compiled(cfg, raw, native, sources, branch, decision)
    acceleration.describe(result)
    return result
