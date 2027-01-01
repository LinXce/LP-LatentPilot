"""Named, inert workflow resources. Resolve only known local library entries, never a supplied path."""

import json
import re
from collections import Counter
from dataclasses import dataclass

from .catalog import BASE, MODEL_PATHS
from .errors import require
from .graph_limits import MAX_NODES
from .library_content import DATA_PATH, DATA_PATHS, resolve_path

PAIR = ("data.slider_negative_dir", "data.slider_positive_dir")
FIELDS = {"model": MODEL_PATHS, "dataset": DATA_PATHS, "pair": PAIR, "output": ("output.parent",)}
MAX_LINKS = MAX_NODES * 2
MAX_RESPONSE = 2**21
LOCAL = re.compile(r"(?:[A-Za-z]:[\\/]|\\|^/|file:|@(?:models|restore|cache|data|output|imports)_)", re.I)


def _name(value):
    # Library names are shared. Never turn an absolute path or a local
    # authorization into an alias, even when it was used as a display name.
    if not value or LOCAL.search(value) or len(value) > 160 or value in (".", ".."):
        return ""
    return value.replace("%", "%25").replace("/", "%2F")


def _signature(values):
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in values.items()))


@dataclass(frozen=True)
class Resource:
    kind: str
    token: str
    values: dict
    base: str = ""


def _variants(row):
    name = _name(row["name"])
    if not name:
        return
    payload = json.loads(row["payload"])
    collection = payload.get("collection") if payload.get("format") == 2 else None
    if collection and collection.get("paired"):
        left, right = (e["params"][DATA_PATH] for e in collection["entries"])
        for orientation, refs in (("forward", (left, right)), ("reverse", (right, left))):
            yield Resource("pair", f"@pair/{name}/{orientation}", dict(zip(PAIR, refs, strict=True)))
        return
    items = collection["entries"] if collection else [{"params": payload}]
    for entry in items:
        label = _name(entry["name"]) if collection else ""
        if not label and collection:
            continue
        kind = row["kind"]
        params = entry["params"]
        base = params[BASE] if kind == "model" else ""
        token = f"@model/{base}/{name}" if base else f"@dataset/{name}"
        if label:
            token += "/" + label
        values = {k: params[k] for k in FIELDS[kind] if params.get(k)}
        if values:
            yield Resource(kind, token, values, base)


def _resources(store, kinds):
    with store.connection() as db:
        for kind in ("model", "dataset"):
            if kind not in kinds and not (kind == "dataset" and "pair" in kinds):
                continue
            for row in db.execute("SELECT kind,name,payload FROM library WHERE kind=?", (kind,)):
                try:
                    yield from _variants(row)
                except (KeyError, ValueError, AttributeError, TypeError):
                    # A damaged unrelated row cannot force an arbitrary fallback.
                    continue


def _request(item, resolve):
    require(isinstance(item, dict), "工作流资源格式不正确")
    kind, base = item.get("kind"), item.get("base", "")
    require(isinstance(kind, str) and kind in FIELDS and isinstance(base, str) and len(base) <= 96,
            "工作流资源类型不正确")
    require(bool(base) == (kind == "model"), "请提供工作流所需的底模类型")
    if resolve:
        token = item.get("token")
        fields = item.get("fields")
        require(set(item) <= {"kind", "base", "token", "fields"} and isinstance(token, str) and
                token.startswith("@" + kind + "/") and len(token) <= 1200 and
                isinstance(fields, list) and 0 < len(fields) <= len(FIELDS[kind]) and
                all(k in FIELDS[kind] for k in fields) and len(set(fields)) == len(fields),
                "资源名称或用途无效")
        return kind, base, token, tuple(sorted(fields))
    values = item.get("values")
    require(set(item) <= {"kind", "base", "values"} and isinstance(values, dict) and values and
            values.keys() <= set(FIELDS[kind]), "工作流路径用途无效")
    for key, value in values.items():
        refs = value if key == "model.search_dirs" else [value]
        require(isinstance(refs, list) and 0 < len(refs) <= 256 and
                all(isinstance(ref, str) and ref.startswith("@") for ref in refs), "请提供本机资源引用")
    return kind, base, _signature(values)


def _identify(store, requests):
    index = dict.fromkeys(requests)
    ambiguous = set()
    for item in _resources(store, {r[0] for r in requests}):
        variants = [item.values]
        # A dataset node can use the named images without using their optional mask.
        if item.kind == "dataset" and len(item.values) == 2:
            variants.append({DATA_PATH: item.values[DATA_PATH]})
        for values in variants:
            key = (item.kind, item.base, _signature(values))
            if key not in index:
                continue
            if index[key] and index[key] != item.token:
                ambiguous.add(key)
            index[key] = item.token
    return [None if key in ambiguous else index[key] for key in requests]


def _bind(roots, resource, fields):
    if resource is None:
        return None
    # Replace the entire known mapping, or none. In particular a changed
    # model layout must never produce a mix of components from two machines.
    if set(fields) != resource.values.keys() and not (
        resource.kind == "dataset" and fields == (DATA_PATH,) and DATA_PATH in resource.values
    ):
        return None
    result = {}
    for k in fields:
        value = resource.values[k]
        for ref in value if isinstance(value, list) else [value]:
            resolve_path(roots, DATA_PATH if k in PAIR else k, ref)
        result[k] = value
    return result


def links(store, roots, body):
    """Read-only and batched. Neither visiting nor granting a resource is implied."""
    entries = body.get("entries")
    require(set(body) == {"action", "entries"} and body["action"] in ("identify", "resolve")
            and isinstance(entries, list) and len(entries) <= MAX_LINKS, "请提供有效的工作流资源列表")
    resolve = body["action"] == "resolve"
    requests = [_request(entry, resolve) for entry in entries]
    if not resolve:
        return {"entries": _identify(store, requests)}
    index = dict.fromkeys(key[:3] for key in requests)
    remaining = MAX_RESPONSE
    for resource in _resources(store, {r[0] for r in requests}):
        key = (resource.kind, resource.base, resource.token)
        if key in index:
            # Never keep a full library's worth of pre-indexed path lists.
            remaining -= len(json.dumps(resource.values, ensure_ascii=False).encode())
            require(remaining >= 0, "匹配的资源路径超过工作流大小限制，请减少路径组")
            index[key] = resource
    found = {}
    remaining = MAX_RESPONSE - len(b'{"entries":[]}')
    for key, count in Counter(requests).items():
        try:
            if key[:3] == ("output", "", "@output/default"):
                folder = roots.data / "output"
                found[key] = {"output.parent": roots.reference(folder, ("output",))} if folder.is_dir() else None
            else:
                found[key] = _bind(roots, index[key[:3]], key[3])
        except (ValueError, OSError):
            found[key] = None
        # Charge each occurrence before FastAPI serializes repeated results.
        remaining -= count * (1 + len(json.dumps(found[key], ensure_ascii=False).encode()))
        require(remaining >= 0, "匹配后的资源引用超过工作流大小限制，请减少重复路径")
    return {"entries": [found[key] for key in requests]}
