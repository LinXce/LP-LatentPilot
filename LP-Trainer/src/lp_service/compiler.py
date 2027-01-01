"""Compile registered nodes to a canonical, engine-validated TOML document."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import tomli_w

from lp_trainer import config
from lp_trainer.files import UserError, fingerprint

from .catalog import accepts, shareable
from .errors import Problem, require
from .graph import Branch
from .modules import MODULES
from .resources import path_role, required_at_binding


@dataclass
class Compiled:
    cfg: dict
    raw: dict
    native: str
    sources: dict
    branch: Branch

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


def _bind(roots, key, value, field):
    if key == "model.search_dirs":
        require(isinstance(value, list), "附加搜索目录需要列表")
        return [str(roots.resolve(ref, ["models"])) for ref in value]
    if field["path"]:
        exists = required_at_binding(key)
        return str(roots.resolve(value, path_role(key), must_exist=exists))
    return value


def _block(n, fields, roots, sources):
    values = {}
    for key, value in n["params"].items():
        field = fields.get(key)
        detail = dict(node=n["id"], field=key)
        require(
            field and accepts(n["kind"], key, field)
            and key not in ("output.directory", "data.subsets"),
            f"该节点不能设置 {key}",
            **detail,
        )
        try:
            value = config.parse_value(key, field_object(field), value)
            if key == "sample.prompts":
                config.validate_prompt_rows(value, field_object(fields["sample.width"]),
                                            field_object(fields["sample.height"]))
            elif field["type"] == "list" and not key.endswith(".blocks"):
                require(all(isinstance(v, str) for v in value), f"{key} 仅支持字符串列表")
            values[key] = _bind(roots, key, value, field)
        except (ValueError, OSError) as exc:
            raise Problem(str(exc), **detail) from exc
        sources[key] = n["id"]
    return values


def _assemble(branch, host, roots, sources):
    """Resolve optional modules per recipient, including ordered, shared subsets."""
    values = {}
    owned = set(host["params"])
    groups = []
    for edge in branch.incoming[host["id"]]:
        source = branch.index[edge["source"]]
        part = MODULES.get(source["kind"])
        if part:
            owned.update(part.fields)
    for edge in branch.incoming[host["id"]]:
        src = branch.index[edge["source"]]
        if src["kind"] == "layer_group":
            origins = {}
            settings = _assemble(branch, src, roots, origins)
            idx = len(groups)
            groups.append({key.split(".", 1)[1]: v for key, v in settings.items()})
            sources["lora.groups"] = host["id"]
            sources[f"lora.groups.{idx}"] = src["id"]
            for key, origin in origins.items():
                sources[f"lora.groups.{idx}." + key.split(".", 1)[1]] = origin
            continue
        if src["kind"] == "value":
            detail = dict(node=src["id"], port="value")
            require(len(src["params"]) == 1, "参数值节点只能提供一个参数", **detail)
            key, value = next(iter(src["params"].items()))
            field = branch.fields.get(key)
            require(field and shareable(key, field) and accepts(host["kind"], key, field),
                    f"当前节点无法接收 {key}", field=key, **detail)
            require(key not in owned, f"{key} 重复设置，请保留一个参数来源", field=key, **detail)
            owned.add(key)
            values.update(_block(dict(id=src["id"], kind=host["kind"], params={key: value}),
                                 branch.fields, roots, sources))
            continue
        part = MODULES.get(src["kind"])
        if not part:
            continue
        # Even when the source specifies no override, its engine defaults apply.
        # Do not allow a hand-edited flow to provide a second hidden value.
        for key in part.fields:
            require(
                key not in host["params"], f"{key} 已由「{part.title}」提供，请移除重复设置",
                node=host["id"], field=key, port=edge["port"],
            )
        values.update(_assemble(branch, src, roots, sources))
    if groups:
        require(not (set(MODULES["layers"].fields) & owned),
                "分组与独立训练范围不能共用，请把选择器连接到分层训练策略", node=host["id"], port="group")
        values["lora.groups"] = groups
    values.update(_block(host, branch.fields, roots, sources))
    return values


def field_object(meta):
    from lp_trainer.components.base import Field

    return Field(**{k: v for k, v in meta.items() if k not in ("owner", "type")})


def _source_data(branch, roots, config_items, sources):
    group = branch.groups["dataset"][0]
    subsets = branch.groups["subset"]
    use_list = len(subsets) > 1 or group.get("subset_list") is True
    defaults = group.get("subset_defaults", {}) if use_list else {}
    keys = group.get("subset_keys", {})
    require(isinstance(defaults, dict) and isinstance(keys, dict), "导入的数据集设置无效", node=group["id"])
    allowed = {"data." + k for k in config.SUBSET_FIELDS if k != "directory"}
    require(defaults.keys() <= allowed, "数据集的默认值含非法参数", node=group["id"])
    if defaults:
        config_items.update(
            _block(dict(id=group["id"], kind="subset", params=defaults), branch.fields, roots, sources)
        )
    directories = set()
    rows = []
    for i, n in enumerate(subsets):
        origins = {}
        params = _assemble(branch, n, roots, origins)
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


def _field_node(branch, host, key):
    """A missing field has no explicit source but can still belong to a connected input."""
    for edge in branch.incoming[host["id"]]:
        part = MODULES.get(edge["port"])
        if part and key in part.fields:
            return _field_node(branch, branch.index[edge["source"]], key)
    return host["id"]


def located(branch, message, sources):
    if message.startswith("lora.groups "):
        import re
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
    who = sources.get(key) or (_field_node(branch, blocks[0], key) if blocks else branch.target)
    return Problem(message, node=who, field=key)


def compile_branch(roots, flow, target, scope="train", *, tuning=False):
    branch = Branch(flow, target, scope)
    flat, sources = {}, {}
    for key in branch.order:
        n = branch.index[key]
        if n["kind"] in ("subset", "value", "layer_group") or n["kind"] in MODULES:
            continue
        params = _assemble(branch, n, roots, sources)
        if n["kind"] == "sample" and n["params"].get("sample.prompts") != []:
            # A connected prompt node must produce a non-empty list. Old native
            # profiles with prompts=[] and no sampling triggers remain inert.
            require(params.get("sample.prompts"), "请连接「采样提示词」并填写至少一项提示词与尺寸",
                    node=_field_node(branch, n, "sample.prompts"), field="sample.prompts", port="prompts")
        if n["kind"] in ("state", "weights"):
            field = "resume." + n["kind"]
            require(params.get(field), "请先选择恢复来源，不能忽略已连接的起点", node=key, field=field)
            if "origin" in n:
                from .history import make_start
                from .store import Store

                origin = n["origin"]
                require(
                    isinstance(origin, dict) and isinstance(origin.get("run_id"), str),
                    "来源标记无效",
                    node=key,
                )
                try:
                    pinned = make_start(
                        Store(roots.home, initialize=False),
                        roots,
                        origin["run_id"],
                        n["kind"],
                        origin.get("asset"),
                        extra=n["params"].get("training.extra_steps") if n["kind"] == "state" else None,
                    )
                except ValueError as exc:
                    raise Problem(str(exc), node=key, field=field) from exc
                require(
                    pinned["params"] == {k: v for k, v in n["params"].items()
                                         if k != "training.extra_steps" or v != 0} and origin == pinned["origin"],
                    "原始恢复来源已改变，请重新选择",
                    node=key,
                    field=field,
                )
        require(not flat.keys() & params.keys(), "多节点重复写入同一参数", node=key)
        flat.update(params)
    flat.update({"components.base_model": branch.model, "components.adapter": branch.method})
    if scope != "model":
        _source_data(branch, roots, flat, sources)
    data_only = scope in ("dataset", "preview") or (scope == "statistics" and not branch.groups["model"])
    if not data_only:
        model = branch.groups["model"][0]
        require(
            any(
                flat.get("model." + k)
                for k in ("root", "search_dirs", "transformer", "text_encoder", "vae", "tokenizer")
            ),
            "请绑定本地管线或模型目录。空目录也可用于检查缺件",
            node=model["id"],
            field="model.root",
        )
        if "model.cache_dir" not in flat:
            flat["model.cache_dir"] = str(roots.default_cache("models"))
        if "model.root" not in flat:
            choices = flat.get("model.search_dirs", [])
            if choices:
                flat["model.root"] = choices[0]
            else:
                source = next(
                    Path(flat["model." + k])
                    for k in ("transformer", "text_encoder", "vae", "tokenizer")
                    if flat.get("model." + k)
                )
                flat["model.root"] = str(source if source.is_dir() else source.parent)
    if scope == "train":
        if tuning:
            # A speed probe never reserves an output directory. An ordinary job
            # must still bind its own output and pass the unmodified checks.
            flat.setdefault("output.parent", str(roots.data / "output"))
        if "runtime.cache_dir" not in flat:
            flat["runtime.cache_dir"] = str(roots.default_cache("encoding"))
        require(
            "output.parent" in flat,
            "请绑定输出根目录",
            node=branch.groups["output"][0]["id"],
            field="output.parent",
        )
        target_path = Path(flat["output.parent"])
        require(
            not target_path.exists() or target_path.is_dir(),
            "输出位置必须是目录",
            node=branch.groups["output"][0]["id"],
            field="output.parent",
        )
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
        who = branch.groups["subset"][exc.index]
        raise Problem(
            f"数据集 {exc.index + 1} · {exc}",
            node=_field_node(branch, who, exc.field), field=exc.field,
        ) from exc
    except (UserError, ValueError, TypeError, OverflowError) as exc:
        raise located(branch, str(exc), sources) from exc
    return Compiled(cfg, raw, native, sources, branch)
