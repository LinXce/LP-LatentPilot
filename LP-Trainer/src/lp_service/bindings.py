"""Bind graph inputs to native parameters and track the source of every value."""

from lp_trainer import config

from .catalog import accepts, field_object, shareable
from .errors import Problem, require
from .modules import KERNEL_PARTS, MODULES
from .resources import path_role, required_at_binding


def _bind(roots, key, value, field):
    if key == "model.search_dirs":
        require(isinstance(value, list), "附加搜索目录需要列表")
        return [str(roots.resolve(ref, ["models"])) for ref in value]
    if field["path"]:
        exists = required_at_binding(key)
        return str(roots.resolve(value, path_role(key), must_exist=exists))
    return value


def bind_block(n, fields, roots, sources):
    """Parse one node, resolving paths only within its authorized roles."""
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
            elif (field["type"] == "list" and key not in ("data.edits", "data.resolutions", "lora.block_ranks")
                  and not key.endswith((".blocks", ".block_lr"))):
                require(all(isinstance(v, str) for v in value), f"{key} 仅支持字符串列表")
            values[key] = _bind(roots, key, value, field)
        except (ValueError, OSError) as exc:
            raise Problem(str(exc), **detail) from exc
        sources[key] = n["id"]
    return values


def _claim_shared(src, host, fields, owned):
    """Validate a shared input as its recipient's field, keeping the original source id."""
    detail = dict(node=src["id"], port="value")
    require(len(src["params"]) == 1, "参数值节点只能提供一个参数", **detail)
    key = next(iter(src["params"]))
    field = fields.get(key)
    require(field and shareable(key, field) and accepts(host["kind"], key, field),
            f"当前节点无法接收 {key}", field=key, **detail)
    require(key not in owned, f"{key} 重复设置，请保留一个参数来源", field=key, **detail)
    owned.add(key)
    return dict(id=src["id"], kind=host["kind"], params=src["params"])


def assemble(branch, host, roots, sources):
    """Resolve optional modules per recipient, including ordered, shared subsets."""
    values = {}
    groups = []
    # Reserve all module fields before any shared values, independent of link order.
    owned = branch.delegated_fields(host["id"])
    owned.update(host["params"])
    direct = {key for edge in branch.incoming[host["id"]] if edge["port"] in KERNEL_PARTS
              for key in KERNEL_PARTS[edge["port"]].fields} if host["kind"] == "runtime" else set()
    for edge in branch.incoming[host["id"]]:
        src = branch.index[edge["source"]]
        if src["kind"] == "layer_group":
            origins = {}
            settings = assemble(branch, src, roots, origins)
            idx = len(groups)
            groups.append({key.split(".", 1)[1]: v for key, v in settings.items()})
            sources["lora.groups"] = host["id"]
            sources[f"lora.groups.{idx}"] = src["id"]
            for key, origin in origins.items():
                sources[f"lora.groups.{idx}." + key.split(".", 1)[1]] = origin
            continue
        if src["kind"] == "value":
            shared = _claim_shared(src, host, branch.fields, owned)
            values.update(bind_block(shared, branch.fields, roots, sources))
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
        if direct and src["kind"] == "precision":
            # Do not erase the shared component's inline fallback for other branches.
            origins = {}
            inherited = assemble(branch, src, roots, origins)
            values.update((k, v) for k, v in inherited.items() if k not in direct)
            sources.update((k, v) for k, v in origins.items() if k not in direct)
        else:
            values.update(assemble(branch, src, roots, sources))
    if groups:
        require(not (set(MODULES["layers"].fields) & owned),
                "分组与独立训练范围不能共用，请把选择器连接到分层训练策略", node=host["id"], port="group")
        values["lora.groups"] = groups
    values.update(bind_block(host, branch.fields, roots, sources))
    return values


def field_node(branch, host, key):
    """A missing field has no explicit source but can still belong to a connected input."""
    if source := branch.module_source(host["id"], key):
        return field_node(branch, branch.index[source], key)
    return host["id"]
