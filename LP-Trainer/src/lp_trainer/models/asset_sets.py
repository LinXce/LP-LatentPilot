"""Local-first, scoped discovery for statically described single-file or sharded families."""

import os
import re
from pathlib import Path

from ..files import UserError
from . import scope
from .discovery import Plan, _hub_home, index_files
from .formats import open_header
from .inventory import inventory
from .transfer import matches, offline

_FOLDERS = {"transformer": ("diffusion_models", "unet", "transformer"),
            "text_encoder": ("text_encoders", "clip", "text_encoder"), "vae": ("vae",)}
_COMPONENT_DIRS = frozenset(n for options in _FOLDERS.values() for n in options)


def _dirs(candidates):
    # Check the authorization boundary before discovering anything outside a selected root.
    return [p for p in dict.fromkeys(candidates) if scope.allowed(p) and p.is_dir()]


def _roots(model, repo):
    sources = []
    if model.get("root"):
        sources.append(Path(model["root"]))
    for part in _FOLDERS:
        if not model.get(part):
            continue
        source = Path(model[part])
        folder = source if source.is_dir() else source.parent
        for nearby in (folder, folder.parent):
            if nearby.name.lower() in _COMPONENT_DIRS:
                sources.append(nearby.parent)
                break
    sources.extend(map(Path, model.get("search_dirs", ())))
    if not scope.scoped():
        sources.extend(p for s in os.getenv("LP_TRAINER_MODELS", "").split(os.pathsep)
                       if s and (p := Path(s).expanduser()).is_absolute())
    candidates = []
    for folder in sources:
        snapshot = folder / repo["id"].split("/")[-1]
        candidates.extend((folder, folder / "models", folder / "split_files", snapshot, snapshot / "split_files"))
    return _dirs(candidates)


def _repos(repo, names):
    """Only consider the pinned revisions for implicit Hub lookups."""
    if scope.scoped():
        return {}
    hub = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or _hub_home() / "hub")
    files = {}
    for name in names:
        spec = repo["files"].get(name)
        if not spec:
            continue
        remote = spec.get("repo_id", repo["id"])
        rev = spec.get("revision", repo["revision"])
        files[name] = (hub / ("models--" + remote.replace("/", "--")) / "snapshots" /
                       rev / spec.get("filename", name))
    return files


def _pinned(plan, names):
    files = _repos(plan.repo, names)
    paths = []
    for name in names:
        if (p := files.get(name)) and p.is_file():
            plan.pinned[p] = plan.repo["files"][name]
        else:
            p = plan.resolve_file(name, ())
        paths.append(p)
    return paths


def _index(path):
    mapping = index_files(path)
    paths = [path.parent / k for k in sorted(set(mapping.values()))]
    for file in paths:
        if not scope.allowed(file) or not file.is_file():
            raise UserError(f"本地索引对应的分片不存在或未授权 {file.name}")
    return [*paths, path]


def _selected(source, part):
    if source.is_file():
        if source.name.endswith(".safetensors.index.json"):
            return _index(source)
        if source.suffix.lower() != ".safetensors":
            raise UserError(f"model.{part} 需要 safetensors 权重或分片索引")
        if re.search(r"-\d+-of-\d+\.safetensors$", source.name):
            return _selected(source.parent, part)
        return [source]
    if not source.is_dir():
        raise UserError(f"显式指定的 model.{part} 不存在 {source}")
    # Merged files may coexist with an obsolete index left by the original HF snapshot.
    files = [p for p in source.glob("*.safetensors") if scope.allowed(p) and p.is_file()]
    single = [p for p in files if not re.search(r"-\d+-of-\d+\.safetensors$", p.name)]
    if len(single) == 1:
        return single
    indices = [p for p in source.glob("*.safetensors.index.json") if scope.allowed(p) and p.is_file()]
    if len(indices) == 1 and not single:
        return _index(indices[0])
    if files and not single and not indices:
        # Allow complete numbered shards with a single prefix even without an index.
        ordered = sorted(files)
        found = [re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", p.name) for p in ordered]
        if (all(found) and len({m[1] for m in found}) == 1
                and all(int(m[2]) == i and int(m[3]) == len(files) for i, m in enumerate(found, 1))):
            return ordered
    raise UserError(f"model.{part} 需要唯一权重或一组完整分片，请明确选择 {source}")


def _find(dirs, aliases, part):
    for alias in aliases:
        if "*" not in alias:
            for folder in dirs:
                path = folder / alias
                if scope.allowed(path) and path.exists():
                    return path
            continue
        matches = {p for folder in dirs for p in folder.glob(alias)
                   if scope.allowed(p) and p.is_file()}
        if len(matches) > 1:
            raise UserError(f"找到多个匹配的 {part}，请明确指定 model.{part}")
        if matches:
            return next(iter(matches))


def _weights(plan, roots, part, aliases):
    if path := plan.explicit.get(part):
        return _selected(path, part)
    names = [k for k in plan.repo["files"] if k.startswith(part + "/")]
    exact = [a for a in aliases if "*" not in a]
    candidates = []
    for root in roots:
        dirs = _dirs([root / d for d in _FOLDERS[part]]) + [root]
        candidates.extend(dirs)
        if folder := _find(dirs, exact, part):
            return _selected(folder, part)
        for folder in dirs:
            if (folder.name.lower() == part or folder.name.lower() in
                    {Path(a).name.lower() for a in aliases if "*" not in a}):
                if any(scope.allowed(folder / p) and (folder / p).is_file()
                       for p in ("model.safetensors", "diffusion_pytorch_model.safetensors",
                                 "model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json")):
                    return _selected(folder, part)
            # Official split paths are also valid inside a downloaded snapshot.
            paths = [folder / plan.repo["files"][n].get("filename", n) for n in names]
            if paths and all(scope.allowed(p) and p.is_file() for p in paths):
                return paths
    if folder := _find(candidates, [a for a in aliases if "*" in a], part):
        return _selected(folder, part)
    if not names:
        raise UserError(f"请在本机提供 model.{part}")
    return _pinned(plan, names)


def _tokenizers(plan, roots, spec, split):
    source = plan.explicit.get("tokenizer")
    if source and source.is_file():
        if len(spec) != 1 or source.name != "tokenizer.json":
            raise UserError("model.tokenizer 需要包含全部分词器的目录")
        return [source]
    if source:
        dirs = [source, source / "tokenizer"]
    else:
        dirs = []
        # A local Hugging Face text encoder often includes the matching tokenizer.
        if len(spec) == 1:
            dirs.extend(p.parent for p in plan.sources.get("text_encoder", []) if p.is_file())
        for root in roots:
            dirs.extend((root / "tokenizer", root, root / "comfy" / "text_encoders"))
            if root.name.lower() == "models":
                dirs.append(root.parent / "comfy" / "text_encoders")
        dirs.extend(r / "text_encoders" for r in roots)
    dirs = _dirs(dirs)
    # Keep paired vocabularies together. Never combine a vocabulary and merges
    # from two competing local tokenizer installations.
    groups = {}
    for key in spec:
        groups.setdefault(Path(key).parent, []).append(key)
    found = {}
    for keys in groups.values():
        folders = dict.fromkeys(Path(p).parent for k in keys for p in (*spec[k], k.removeprefix("tokenizer/")))
        partial = {}
        for root in dirs:
            for folder in folders:
                candidates = {k: root / folder / Path(k).name for k in keys}
                available = {k: p for k, p in candidates.items() if scope.allowed(p) and p.is_file()}
                if len(available) > len(partial):
                    partial = available
                if len(partial) == len(keys):
                    break
            if len(partial) == len(keys):
                break
        if partial and len(partial) < len(keys):
            # Fill a partial install only when its files match the same pinned vocabulary.
            # A custom vocabulary cannot be safely paired with an unrelated merges file.
            for key, path in partial.items():
                pin = plan.repo["files"].get(key)
                if not pin or not matches(path, pin):
                    raise UserError(f"本地分词器不完整且与固定版本不匹配，请在同一目录补齐 {path.parent}")
                plan.pinned[path] = pin
        found.update(partial)
    if not found and split:
        for root in dirs:
            for folder in ("", *split):
                paths = [root / folder / name for name in ("vocab.json", "merges.txt", "tokenizer_config.json")]
                if all(scope.allowed(p) and p.is_file() for p in paths):
                    return paths
    if source and not found:
        raise UserError("model.tokenizer 指定目录内没有匹配的分词器文件")
    paths = []
    for name in spec:
        paths.extend([found[name]] if name in found else _pinned(plan, [name]))
    return paths


def plan_assets(model, repo, *, weights, tokenizers, split_tokenizer=(), transformer_only=False):
    """Resolve paths only. No network, model execution, tensor allocation or downloads."""
    cache = Path(model["cache_dir"]) if model.get("cache_dir") else _hub_home() / "lp-trainer"
    plan = Plan(repo, cache, offline(model), model.get("max_download_gib", 0.))
    if transformer_only:
        weights = {"transformer": weights["transformer"]}
    for part in (("transformer",) if transformer_only else (*weights, "tokenizer")):
        if source := model.get(part):
            path = Path(source)
            if not scope.allowed(path) or not path.exists():
                raise UserError(f"显式指定的 model.{part} 不存在或未授权 {path}")
            plan.explicit[part] = path
    roots = _roots(model, repo)
    for part, aliases in weights.items():
        plan.sources[part] = _weights(plan, roots, part, aliases)
    if not transformer_only:
        plan.sources["tokenizer"] = _tokenizers(plan, roots, tokenizers, split_tokenizer)
    scope.verify(plan)
    return plan


def inspect_part(name, paths, inspect):
    if name == "tokenizer":
        return inspect(name, paths)
    shards = [p for p in paths if p.suffix.lower() == ".safetensors"]
    if not shards:
        raise UserError(f"{name} 缺少 safetensors 权重")
    index = next((p for p in paths if p.name.endswith(".safetensors.index.json")), None)
    if len(shards) > 1 or index:
        actual = {}
        for path in shards:
            with open_header(path) as f:
                for key in f.keys():
                    if key in actual:
                        raise UserError(f"{name} 权重重复 {key}")
                    actual[key] = path.name
        if index and actual != index_files(index):
            raise UserError(f"{name} 分片键与索引不匹配 {index}")
    return {**inspect(name, shards), "shards": [str(p) for p in shards]}


def resolve_assets(plan, *, full, acquire=False, emit=None, inspect):
    """Check all available component headers before acquiring any missing components."""
    emit = emit or (lambda *args, **kwargs: None)
    missing = set(plan.missing.values())
    if missing:
        emit("model_plan", **plan.summary())
        if acquire and not plan.strict:
            for name, paths in plan.sources.items():
                for path in paths:
                    if path not in missing and (pin := plan.pinned.get(path)):
                        if path.stat().st_size != pin["size"] or (name == "tokenizer" and not matches(path, pin)):
                            raise UserError(f"模型缓存与固定版本不符 {path}")
                if missing.isdisjoint(paths):
                    inspect_part(name, paths, inspect)
    plan.ensure(acquire, emit)
    return inventory(plan, full, emit, lambda name, paths: inspect_part(name, paths, inspect))
