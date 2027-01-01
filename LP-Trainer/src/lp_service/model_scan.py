"""Bounded, user-initiated inventory. Inspect headers on CPU, never fetch or copy model files."""

import math
import os
from collections import deque
from pathlib import Path

from lp_trainer.components.anima.assets import WEIGHTS as ANIMA
from lp_trainer.components.krea2.assets import WEIGHTS as KREA
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import file_stamp, fingerprint
from lp_trainer.models.discovery import COMPONENTS, _variant
from lp_trainer.models.formats import open_header
from lp_trainer.models.scope import limited_to

from . import model_packages, model_signatures
from .catalog import BASE
from .errors import Problem, require
from .library_content import model_config
from .model_locations import comfy_root, model_directory, selected
from .onboarding import add_model
from .resources import authorized

_SKIP = {"loras", "lycoris", "custom_nodes", "node_modules", "__pycache__", "venv", "python_embeded",
         "embeddings", "upscale_models", "controlnet", "output", "input", "web", "extensions"}
_MOSS_ALIAS = {
    "text_encoder": ("qwen3.5_9b.safetensors", "qwen3.5_9b_bf16.safetensors", "qwen_3.5_9b.safetensors",
                     "qwen3_5_9b.safetensors", "qwen3.5_9b_w4a8_gptq.safetensors", "qwen3.5_9b_int8_convrot.safetensors"),
    "vae": ("flux2-vae.safetensors", "flux2_vae.safetensors", "flux2-vae_small.safetensors"),
}
_NAMED = {name.casefold() for group in (ANIMA, KREA, _MOSS_ALIAS)
          for names in group.values() for name in names}
_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError, RecursionError)


def _walk(folders, warnings):
    """Keep directory cost predictable even if users select their entire portable installation."""
    pending = deque((p, 0) for p in folders)
    seen = set()
    budget = 24000
    while pending:
        path, depth = pending.popleft()
        if path in seen:
            continue
        if len(seen) >= 384 or budget <= 0:
            warnings.append("子目录或文件过多，仅检查了部分文件。可直接选择模型所在目录继续扫描。")
            break
        seen.add(path)
        try:
            with os.scandir(path) as entries:
                files, subdirs = [], []
                for entry in entries:
                    budget -= 1
                    if budget < 0:
                        break
                    if (entry.name.startswith(".") or entry.is_symlink()
                            or (os.name == "nt" and entry.is_junction())):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if depth < 3 and entry.name.casefold() not in _SKIP:
                            subdirs.append(Path(entry.path))
                    elif entry.name.lower().endswith((".safetensors", ".json")):
                        files.append(Path(entry.path))
                pending.extend((child, depth + 1) for child in sorted(subdirs))
                yield path, sorted(files)
        except OSError:
            warnings.append(f"无法读取目录 {path}")


def _indices(folders, warnings):
    anchors, files, components, packages = [], {}, {}, {}
    unknown = []
    known = {p.relative(key, part): p for key in REGISTRY.models
             for part, variants in model_packages.choices(key).items() for p in variants}
    for directory, found in _walk(folders, warnings):
        kind = directory.name.casefold()
        relative = Path(*directory.parts[-3:])
        if relative in known:
            if all((directory / file.name).is_file() for file in known[relative].files):
                packages.setdefault(relative, directory)
            continue
        if directory in folders and kind in COMPONENTS:
            # Component folders can be granted separately, without permission for their parent.
            if kind == "tokenizer" or any(f.suffix == ".safetensors" for f in found):
                components.setdefault(kind, directory)
        elif kind in ("transformer", "text_encoder", "tokenizer"):
            if directory.parent not in folders and any(directory.is_relative_to(p) and directory != p for p in folders):
                anchors.append(directory.parent)
        if directory.name.lower() in ("qwen3-vl-4b-instruct", "krea-2-raw"):
            files.setdefault(directory.name.lower(), directory)
        standalone = not (kind in COMPONENTS and any(p.name == "config.json" for p in found))
        for file in found:
            name = file.name.casefold()
            if file.suffix.casefold() == ".safetensors":
                files.setdefault(name, file)
                if (standalone and name not in _NAMED and not _variant(name)
                        and not any(token in name for token in ("-of-", "lora", "lokr", "lycoris"))):
                    unknown.append(file)
    return list(dict.fromkeys(anchors))[:16], files, components, packages, model_signatures.identify(unknown, warnings)


def _stored(key, packages):
    """Match downloaded pieces by their manifest, including shared vocabularies and VAEs."""
    result = {}
    if packages:
        for part, variants in model_packages.choices(key).items():
            for option in variants:
                if path := packages.get(option.relative(key, part)):
                    result.setdefault(part, []).append(path)
    return result


def _matches(files, key, model, recognized, warnings):
    aliases = ANIMA if key == "anima" else KREA if key == "krea2" else _MOSS_ALIAS
    explicit = {}
    for part, names in aliases.items():
        match = next((files[name.lower()] for name in names if name.lower() in files), None)
        if match:
            explicit[part] = match
    if key.startswith("moss_image_"):
        weights = [file for name, file in files.items() if _variant(name) == model.variant and
                   not any(word in name for word in ("lora", "lokr", "vae", "text_encoder", "-of-"))]
    else:
        weights = [explicit.pop("transformer")] if "transformer" in explicit else []
    for family in ((model.variant, "moss") if key.startswith("moss_image_") else (key,)):
        for part, matches in recognized.get(family, {}).items():
            if part == "transformer":
                weights.extend(matches)
            elif len(matches) == 1:
                explicit.setdefault(part, matches[0])
    weights = list(dict.fromkeys(weights))
    if len(weights) > 8:
        warnings.append(f"{model.label} 匹配到多个主模型，先检查前 8 个。可缩小范围继续扫描。")
    return explicit, weights[:8]


def _precision(part, details):
    layouts = details.get("quantization", {})
    formats = {v["format"] for v in layouts.values()}
    if "asym_w4a8_int8" in formats:
        return "W4A8"
    if "nvfp4" in formats:
        return "NVFP4"
    if "int8_tensorwise" in formats:
        return "INT8 ConvRot" if any(q["rotation"] for q in layouts.values()) else "INT8"
    if "float8_e4m3fn" in formats:
        return "FP8"
    if part == "tokenizer":
        return ""
    file = next((item["path"] for item in details.get("files", []) if item["path"].endswith(".safetensors")), None)
    if not file:
        return ""
    with open_header(file) as state:
        counts = {}
        for name in state.keys():
            view = state.get_slice(name)
            dtype = view.get_dtype()
            if dtype in ("BF16", "F16", "F32"):
                counts[dtype] = counts.get(dtype, 0) + math.prod(view.get_shape())
        return {"F16": "FP16", "F32": "FP32", "BF16": "BF16"}.get(max(counts, key=counts.get, default=""), "")


def _plan(roots, params, scope):
    config = model_config(roots, params)
    component = REGISTRY.resolve(config).model
    with limited_to(scope):
        return component, component.plan(config["model"]), config["model"]


def _component(base, part, paths):
    """A recognizable filename alone is not evidence that an incomplete pipeline is reusable."""
    if base.startswith("moss_image_"):
        from lp_trainer.models.inputs import inspect_part
        from lp_trainer.models.tokenizer import validate

        if part == "tokenizer":
            validate(paths)
        details = inspect_part(part, paths)
    else:
        from lp_trainer.components.anima import assets as anima
        from lp_trainer.components.krea2 import assets as krea
        from lp_trainer.models.asset_sets import inspect_part

        details = inspect_part(part, paths, (anima if base == "anima" else krea).inspect)
    return {**details, "files": [{"path": str(path)} for path in paths]}


def local_stamps(roots, base, selections):
    """Check selected local parts before committing to a large network transfer."""
    if not selections:
        return []
    scope = authorized(roots)
    params = {BASE: base, **{"model." + part: ref for part, ref in selections.items()}}
    stamps = []
    try:
        _, plan, _ = _plan(roots, params, scope)
        for part in selections:
            paths = plan.sources[part]
            require(set(plan.missing.values()).isdisjoint(paths), f"本地 {part} 分件不完整，请重新选择")
            _component(base, part, paths)
            stamps.extend((str(path), file_stamp(path.stat())) for path in paths)
    except _ERRORS as exc:
        raise Problem(f"本地分件不匹配。{exc}") from exc
    return stamps


def _compact(roots, params, plan):
    # Pin standalone weights. Keep a whole pipeline directory for indexed shards and tokenizers.
    result = {BASE: params[BASE]}
    local = set()
    pending = set(plan.missing.values())
    for part, paths in plan.sources.items():
        files = [p for p in paths if p not in pending and plan._origin(part, p) not in ("cache", "profile")]
        local.update(files)
        shards = [p for p in files if p.suffix == ".safetensors"]
        if part != "tokenizer" and shards and pending.isdisjoint(paths):
            value = shards[0] if len(shards) == 1 else shards[0].parent
            result["model." + part] = roots.reference(value, ("models",))
        if part == "tokenizer" and files and pending.isdisjoint(paths):
            common = Path(os.path.commonpath([p.parent for p in files])) if len({p.drive for p in files}) == 1 else None
            if common and any(common.is_relative_to(Path(r["path"])) for r in roots.items.values()
                              if r["role"] == "models"):
                result["model.tokenizer"] = roots.reference(common, ("models",))
    dirs = []
    for ref in [params["model.root"], *params.get("model.search_dirs", [])]:
        directory = roots.resolve(ref, ("models",))
        if (any(f.is_relative_to(directory) for f in local)
                and not any(directory.is_relative_to(roots.resolve(parent, ("models",))) for parent in dirs)):
            dirs.append(ref)
    result["model.root"] = (dirs or [params["model.root"]])[0]
    if len(dirs) > 1:
        result["model.search_dirs"] = dirs[1:]
    return result


def verify(roots, params, scope=None, *, compact=False):
    """Verify the exact same settings a library user will apply to a real training branch."""
    scope = authorized(roots) if scope is None else scope
    model, plan, config = _plan(roots, params, scope)
    if compact:
        candidate = _compact(roots, params, plan)
        if candidate != params:
            try:
                next_model, other, cfg = _plan(roots, candidate, scope)
                if plan.sources == other.sources:
                    params, model, plan, config = candidate, next_model, other, cfg
            except _ERRORS:
                pass
    data = dict(id=model.id, name=model.label, params=params, parts=[], missing=[])
    details = {}
    if not plan.missing:
        with limited_to(scope):
            details = model.resolve(config, plan=plan, full=False)
    stamps = []
    for part, paths in plan.sources.items():
        files = []
        if any(p in plan.missing.values() for p in paths):
            data["missing"].append(part)
        elif plan.missing:
            try:
                details[part] = _component(model.id, part, paths)
            except _ERRORS:
                data["missing"].append(part)
                data["params"] = {k: v for k, v in data["params"].items() if k != "model." + part}
                data.setdefault("incompatible", []).append(part)
                continue
        for path in paths:
            if path in plan.missing.values():
                continue
            stamps.append((str(path), file_stamp(path.stat())))
            if plan._origin(part, path) != "profile":
                files.append(str(path))
        data["parts"].append(dict(kind=part, files=files, precision=_precision(part, details.get(part, {}))))
    if not data["missing"] and stamps:
        data["proof"] = fingerprint([params, stamps])
    return data


def scan(roots, refs):
    chosen = selected(roots, refs)
    warnings = []
    dirs = {}
    for folder in chosen:
        app = comfy_root(folder)
        main = model_directory(app)
        dirs[main] = roots.reference(main, ("models",))
    anchors, files, components, packages, recognized = _indices(dirs, warnings)
    main_dirs = set(dirs)
    for folder in anchors:
        dirs.setdefault(folder, roots.reference(folder, ("models",)))
    scope = [*chosen, roots.data / "cache"]
    models = []
    for key, model in REGISTRY.models.items():
        extras, weights = _matches(files, key, model, recognized, warnings)
        stored = _stored(key, packages)
        for part, path in components.items():
            if part != "transformer" or not key.startswith("moss_image_") or _variant(str(path)) in (None, model.variant):
                extras.setdefault(part, path)
        for part, paths in stored.items():
            extras.setdefault(part, paths[0])
        inputs = [ref for path, ref in dirs.items() if path in main_dirs or
                  (key.startswith("moss_image_") and _variant(path.name) in (None, model.variant))]
        if not inputs:
            continue
        base = {BASE: key, "model.root": inputs[0]}
        if len(inputs) > 1:
            base["model.search_dirs"] = inputs[1:]
        explicit = {"model." + k: roots.reference(v, ("models",)) for k, v in extras.items()}
        attempts = []
        if len(stored) == len(COMPONENTS):
            # Preserve the exact payload originally registered by Downloads.
            for dit in stored["transformer"]:
                params = {BASE: key}
                for part, paths in stored.items():
                    origin = dit if part == "transformer" else paths[0]
                    params["model." + part] = roots.reference(origin, ("models",))
                attempts.append(params)
        attempts.append(base)
        if key.startswith("moss_image_"):
            # Distinct custom pipelines can both have an identically named transformer/model.safetensors.
            pipelines = [path for path in dirs if _variant(str(path)) in (None, model.variant)
                         and (path / "transformer").is_dir()]
            if len(pipelines) > 1:
                attempts.extend({BASE: key, "model.root": dirs[path]} for path in pipelines[:8])
        if explicit:
            attempts.append({**base, **explicit})
        for file in weights:
            attempts.append({**base, **explicit, "model.transformer": roots.reference(file, ("models",))})
        best, ready, problems = None, {}, []
        for params in attempts:
            try:
                item = verify(roots, params, scope, compact="model.root" in params)
                if "proof" in item:
                    signature = tuple(next(p["files"] for p in item["parts"] if p["kind"] == "transformer"))
                    ready.setdefault(signature, item)
                elif best is None or len(item["missing"]) < len(best["missing"]):
                    best = item
            except _ERRORS as exc:
                problems.append(str(exc)[:300])
        if ready:
            models.extend(ready.values())
        else:
            item = best or dict(id=key, name=model.label, params=base, parts=[], missing=list(COMPONENTS))
            if problems and best is None:
                item["error"] = problems[0]
            models.append(item)
    groups = {}
    for row in models:
        if "proof" in row:
            dit = next(p for p in row["parts"] if p["kind"] == "transformer")
            groups.setdefault(tuple(dit["files"]), []).append(row)
    for group in groups.values():
        if len(group) > 1:
            for row in group:
                row["shared"] = True
    models.sort(key=lambda row: ("proof" not in row, len(row["missing"])))
    return {"models": models, "warnings": warnings[:12]}


def _title(checked):
    dit = next(p for p in checked["parts"] if p["kind"] == "transformer")
    labels = [checked["name"], dit["precision"]]
    weights = [Path(path) for path in dit["files"] if path.lower().endswith(".safetensors")]
    if len(weights) == 1:
        path = weights[0]
        if path.stem.lower() in ("model", "diffusion_pytorch_model"):
            if path.parent.name.lower() == "transformer":
                labels.append(path.parent.parent.name)
        elif path.name.lower() not in _NAMED and not _variant(path.name):
            labels.append(path.stem)
    return " · ".join(part for part in labels if part and part.isprintable())[:106].rstrip()


def save(library, items):
    require(isinstance(items, list) and 0 < len(items) <= 32, "请勾选已找到全部分件的底模")
    pending = []
    for row in items:
        require(isinstance(row, dict) and isinstance(row.get("params"), dict)
                and isinstance(row.get("proof"), str), "请重新扫描本地目录")
        try:
            checked = verify(library.roots, row["params"])
        except _ERRORS as exc:
            raise Problem(f"模型文件已变化或不匹配，请重新扫描。{exc}", status=409) from exc
        require(checked.get("proof") == row["proof"], "模型文件已变化，请重新扫描后再导入", status=409)
        pending.append((_title(checked), checked["params"]))
    return {"items": [add_model(library, name, params) for name, params in pending]}
