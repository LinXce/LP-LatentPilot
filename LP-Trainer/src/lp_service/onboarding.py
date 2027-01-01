"""One-shot setup helper. Inspect user-selected directories, never load or download a model."""

import json
import sys
from pathlib import Path

from lp_trainer import config
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import UserError, exclusive_lock, file_stamp, fingerprint, plain_path
from lp_trainer.models.scope import limited_to

from .errors import require
from .model_locations import comfy_root
from .paths import default_home, suite_root
from .resources import safe_root


def _folders(directory, encoder):
    require(isinstance(directory, str) and isinstance(encoder, str), "请选择本地模型目录")
    # Model parsing expands Windows short names. Check links before resolving
    # and compare every file with the same canonical directory spelling.
    chosen = comfy_root(safe_root(directory).resolve(strict=True))
    subdir = chosen / "models"
    root = safe_root(subdir) if subdir.is_dir() else chosen
    tokens = chosen / "comfy/text_encoders"
    # Selecting just .../models does not authorize its siblings.
    tokenizer = safe_root(tokens) if root != chosen and tokens.is_dir() else None
    return root, tokenizer, safe_root(encoder).resolve(strict=True) if encoder else None


def _inspect(key, model, root, tokens, encoder):
    options = {"root": str(root), "offline": True, "cache_dir": str(root / ".lp-inventory-only")}
    if key == "krea2" and encoder:
        options["text_encoder"] = str(encoder)
    cfg = config.parse({"schema_version": 1, "components": {"base_model": key}, "model": options},
                       root, models_only=True)
    grants = [root] + [p for p in (tokens, encoder if key == "krea2" else None) if p]
    with limited_to(grants):
        plan = model.plan(cfg["model"])
        origins = plan.summary()["origins"]
    missing, files = [], []
    for kind, paths in plan.sources.items():
        for path, origin in zip(paths, origins[kind], strict=True):
            if origin == "pending":
                missing.append(kind)
            else:
                file = plain_path(path)
                # Local split checkpoints can use a fixed architecture profile shipped
                # by the engine. It does not authorize the engine directory as a root.
                require(origin == "profile" or any(file.is_relative_to(p) for p in grants),
                        "模型文件位于所选目录之外")
                files.append((str(file), file_stamp(file.stat())))
    used = [str(root)] + [str(p) for p in grants[1:]
                          if p != root and any(Path(f[0]).is_relative_to(p) for f in files)]
    result = {"id": key, "name": model.label, "files": len(files), "missing": len(plan.missing),
              "parts": sorted(set(missing)), "folders": list(dict.fromkeys(used))}
    if not missing and not plan.missing and files:
        # A Diffusers layout may look complete for several unrelated families.
        # Read tensor headers and component configs only, never bulk weights.
        with limited_to(grants):
            model.resolve(cfg["model"], plan=plan, full=False)
        result["proof"] = fingerprint([key, options, files])
        result["weights"] = fingerprint([str(p) for p in plan.sources["transformer"]
                                         if p.suffix == ".safetensors"])
    return result


def scan(directory, encoder=""):
    """Do not create a workspace or grant a path during discovery."""
    args = _folders(directory, encoder)
    choices = []
    for key, model in REGISTRY.models.items():
        try:
            choices.append(_inspect(key, model, *args))
        except (ValueError, OSError, TypeError, KeyError, IndexError, OverflowError) as exc:
            choices.append({"id": key, "name": model.label, "error": str(exc)[:320]})
    weights = [item.pop("weights", None) for item in choices]
    for item, key in zip(choices, weights, strict=True):
        if key and weights.count(key) > 1:
            item["shared_weights"] = True
    return {"models": choices}


def add_model(library, name, payload, *, include_id=True):
    from .library_content import inspect
    from .library_order import normalized

    with library.store.connection() as db:
        names = set()
        for row in db.execute("SELECT id,name,normalized,payload FROM library WHERE kind='model'"):
            names.add(row["normalized"])
            record = json.loads(row["payload"])
            variants = record.get("collection", {}).get("entries", [])
            if record == payload or any(entry.get("params") == payload for entry in variants):
                return {"name": row["name"], "created": False, **({"id": row["id"]} if include_id else {})}
    require(not inspect(library.roots, "model", payload)["missing"], "资源库无法解析全部文件，请手动检查模型路径")
    label = name
    n = 1
    while normalized(label) in names:
        n += 1
        label = f"{name} · 本地 {n}"
    saved = library.save({"kind": "model", "name": label, "payload": payload})
    return {"name": label, "created": True, **({"id": saved["id"]} if include_id else {})}


def register(directory, encoder, selected):
    """Confirm current files against the scan and reuse matching records without editing them."""
    from .library import Library
    from .resources import Roots
    from .store import Store

    require(isinstance(selected, dict) and selected and selected.keys() <= REGISTRY.models.keys(),
            "请勾选已找到文件的底模")
    root, tokens, extra = _folders(directory, encoder)
    pending = []
    for key, proof in selected.items():
        item = _inspect(key, REGISTRY.models[key], root, tokens, extra)
        require(isinstance(proof, str) and proof == item.get("proof"), "文件或目录已变化，请重新扫描")
        pending.append(item)
    home = plain_path(default_home())
    project = suite_root()
    require(project is not None, "请用完整项目启动模型导入")
    local = plain_path(project / "local")
    local.mkdir(exist_ok=True)
    with exclusive_lock(local / "setup.lock"):
        require(home == default_home(), "工作区已变化，请重新打开向导")
        home.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(home / "launcher.lock"), exclusive_lock(home / "service.lock"):
            roots = Roots(home)
            library = Library(Store(home), roots)
            results = []
            for item in pending:
                refs = {p: roots.add("models", p) for p in item["folders"]}
                params = {"components.base_model": item["id"], "model.root": refs[str(root)]}
                if item["id"] == "krea2" and extra and str(extra) in refs:
                    params["model.text_encoder"] = refs[str(extra)]
                results.append(add_model(library, item["name"], params, include_id=False))
            return {"items": results}


if __name__ == "__main__":
    try:
        request = json.load(sys.stdin)
        if sys.argv[1:] == ["scan"]:
            reply = scan(**request)
        elif sys.argv[1:] == ["register"]:
            reply = register(**request)
        else:
            raise UserError("未知操作")
    except (OSError, ValueError, TypeError) as error:
        reply = {"error": str(error)}
    print(json.dumps(reply, ensure_ascii=False))
