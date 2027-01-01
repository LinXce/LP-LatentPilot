"""Discover ComfyUI layouts without executing a ComfyUI installation or granting YAML paths."""

import os
from pathlib import Path

from lp_trainer.files import enclosing_run, plain_path

from .errors import require

# Only component folders are relevant. Never import executable code, LoRAs or output paths.
_CATEGORIES = {"diffusion_models", "unet", "checkpoints", "diffusers", "text_encoders", "clip",
               "vae", "tokenizers", "tokenizer"}
LIMIT = 48


def destination(roots, ref):
    """Only a user-granted models directory or this project's own models root."""
    require(isinstance(ref, str), "请选择已授权的模型目录")
    folder = roots.resolve(ref, ("models",)) if ref else plain_path(roots.data / "models")
    require(not folder.exists() or folder.is_dir(), "模型目录被同名文件占用")
    require(not ref or folder.is_dir(), "请选择模型目录")
    require(enclosing_run(folder) is None, "不能将模型写入训练输出中")
    return folder


def _local(folder):
    return (not folder.drive.startswith("\\\\") and not str(folder).startswith(("//", "\\\\"))
            and folder != folder.parent)


def comfy_root(folder):
    """A portable bundle often wraps the entire application in a ComfyUI/ subdirectory."""
    for place in (folder / "ComfyUI", folder):
        try:
            if plain_path(place / "models").is_dir():
                return place
        except (OSError, ValueError):
            continue
    return folder


def model_directory(app):
    try:
        models = plain_path(app / "models")
        if models.is_dir():
            return models
    except (OSError, ValueError):
        pass
    return app


def selected(roots, refs):
    require(isinstance(refs, list) and 1 <= len(refs) <= LIMIT, f"请选择 1 到 {LIMIT} 个模型目录")
    paths = {}
    for ref in refs:
        folder = roots.resolve(ref, ("models",))
        require(folder.is_dir(), "请选择模型目录")
        paths.setdefault(folder, ref)
    return paths


def _config(file):
    import yaml

    with plain_path(file).open("rb") as stream:
        data = stream.read(128 * 1024 + 1)
    require(len(data) <= 128 * 1024, "路径配置超过 128 KiB")
    try:
        # Do not construct aliases or unbounded nested mappings from local config files.
        depth = 0
        for event in yaml.parse(data, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.events.CollectionStartEvent):
                depth += 1
            if isinstance(event, yaml.events.CollectionEndEvent):
                depth -= 1
            require(depth <= 5 and not isinstance(event, yaml.events.AliasEvent),
                    "路径配置不支持别名或多层嵌套")
        groups = yaml.safe_load(data) or {}
    except (yaml.YAMLError, UnicodeError, RecursionError) as exc:
        raise ValueError("无法读取 extra_model_paths.yaml，请检查缩进和路径") from exc
    require(isinstance(groups, dict), "路径配置应为分组目录")
    return groups


def _absolute(base, value):
    # A YAML file is not an authority to read arbitrary process environment variables.
    require(isinstance(value, str) and value.isprintable() and len(value) <= 2048,
            "忽略了格式无效的路径")
    value = value.strip()
    for key in ("USERPROFILE", "HOME"):
        value = value.replace("%" + key + "%", str(Path.home())).replace("$" + "{" + key + "}", str(Path.home()))
        value = value.replace("$" + key, str(Path.home()))
    if value.startswith(("~/", "~\\")):
        value = str(Path.home() / value[2:])
    require("$" not in value and "%" not in value and not value.startswith(("~", "\\\\", "//")),
            "忽略了网络路径、用户别名或未知环境变量")
    folder = base / value
    require(_local(folder) and folder.is_absolute() and ":" not in str(folder)[len(folder.drive):],
            "不支持的外部模型目录")
    result = Path(os.path.abspath(folder))
    require(_local(result), "不能直接使用磁盘根目录")
    return result


def _paths(groups, parent, warnings):
    for settings in groups.values():
        if not isinstance(settings, dict):
            continue
        try:
            base = _absolute(parent, settings.get("base_path") or ".")
        except ValueError as exc:
            warnings.append(str(exc))
            continue
        for key, value in settings.items():
            if key not in _CATEGORIES or not value:
                continue
            for item in (value if isinstance(value, list) else [value]):
                if not isinstance(item, str):
                    continue
                for line in item.splitlines():
                    if line.strip():
                        try:
                            yield _absolute(base, line), key, settings.get("is_default") is True
                        except ValueError as exc:
                            warnings.append(str(exc))


def layout(roots, refs):
    """Only read config in an explicitly selected folder. Never stat an unapproved external path."""
    locations = selected(roots, refs)
    suggested, warnings, detected = {}, [], []
    for folder in locations:
        app = comfy_root(folder)
        main = model_directory(app)
        detected.append(str(plain_path(main)))
        if main == app and app.name.casefold() == "models":
            warnings.append("只选 models 无法读取同级分词器或路径配置。建议选择上一级 ComfyUI。")
        for base in dict.fromkeys((app, folder)):
            try:
                file = plain_path(base / "extra_model_paths.yaml")
                if not file.is_file():
                    continue
                for path, kind, preferred in _paths(_config(file), base, warnings):
                    if len(suggested) >= LIMIT:
                        warnings.append("配置目录过多，仅列出前 48 个。")
                        break
                    # Only an existing grant permits checking that a directory still exists.
                    ref = ""
                    unavailable = False
                    for entry in roots.items.values():
                        origin = Path(entry["path"])
                        if entry["role"] == "models" and path.is_relative_to(origin):
                            ref = "@" + entry["id"] + ("/" + path.relative_to(origin).as_posix()
                                                      if path != origin else "")
                            try:
                                unavailable = not roots.resolve(ref, ("models",)).is_dir()
                            except (OSError, ValueError):
                                unavailable = True
                            break
                    suggested.setdefault(path, dict(path=str(path), kind=kind, preferred=preferred, ref=ref,
                                                    unavailable=unavailable))
            except (ValueError, OSError) as exc:
                warnings.append(str(exc)[:240])
    return dict(detected=detected, warnings=list(dict.fromkeys(warnings))[:12],
                external=sorted(suggested.values(), key=lambda p: not p["preferred"]))


def authorize(roots, refs, paths):
    """The native confirmation keeps the YAML file and API clients from granting access alone."""
    options = {row["path"] for row in layout(roots, refs)["external"] if not row["ref"]}
    require(isinstance(paths, list) and 0 < len(paths) <= LIMIT and
            all(isinstance(p, str) and p in options for p in paths), "路径配置已变化，请重新读取")
    if roots.choose("confirm_models", details=list(dict.fromkeys(paths))) != "yes":
        return {"refs": [], "warnings": []}
    added, warnings = [], []
    for path in dict.fromkeys(paths):
        try:
            added.append(roots.add("models", path))
        except (OSError, ValueError):
            warnings.append(f"目录不存在或不可用 {path}")
    return {"refs": added, "warnings": warnings}
