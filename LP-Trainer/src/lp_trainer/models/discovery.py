"""Read-only component resolution shared by plan, check, fetch and training."""

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..files import UserError, plain_path, read_json
from . import scope
from .local_profiles import profile, split_tokenizer
from .transfer import download, offline

CATALOG = read_json(Path(__file__).with_name("catalog.json"))
COMPONENTS = ("transformer", "text_encoder", "vae", "tokenizer")
SPLIT = {"transformer": "diffusion_models", "text_encoder": "text_encoders", "vae": "vae"}


def _variant(name):
    match = re.search(r"moss[-_ ]?image[-_ ](base|sft)(?:\W|_|$)", name, re.I)
    return match[1].lower() if match else None


def _dit_variant(source):
    """Recognize a split weight, a model-specific folder or a pipeline's transformer/."""
    if tag := _variant(source.name) or _variant(source.parent.name):
        return tag
    if source.parent.name.lower() == "transformer":
        return _variant(source.parent.parent.name)
    return None


def infer_variant(model):
    """Honor a named single-file DiT before inferring a variant from a pipeline."""
    if model.get("transformer"):
        source = Path(model["transformer"])
        if tag := _dit_variant(source):
            return tag
    if model.get("root"):
        return _variant(Path(model["root"]).name)
    return None


def _hub_home():
    return Path(os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME")
                or Path.home() / ".cache") / "huggingface").expanduser().absolute()


def _roots(model, variant):
    """Only inspect known paths. Never recursively scan all disks or use an empty path."""
    dirs = []
    if model["root"]:
        dirs.append(Path(model["root"]))
    for key in COMPONENTS:
        if not model[key]:
            continue
        path = Path(model[key])
        folder = path if path.is_dir() else path.parent
        # A split file is often one model-specific subfolder below ComfyUI's
        # diffusion_models, text_encoders or vae directory.
        for base in (folder, folder.parent):
            if base.name.lower() in (*COMPONENTS, *SPLIT.values(), "clip", "unet"):
                dirs.append(base.parent)
                break
    dirs.extend(Path(x) for x in model["search_dirs"])
    if not scope.scoped():
        dirs.extend(Path(x).expanduser() for x in os.getenv("LP_TRAINER_MODELS", "").split(os.pathsep)
                    if x and Path(x).expanduser().is_absolute())
    roots = []
    for folder in dirs:
        if folder.name.lower() == "comfyui":
            folder = folder / "models"
        parent = folder.parent if _variant(folder.name) else folder
        preferred = parent / CATALOG[variant]["id"].split("/")[1]
        other = "sft" if variant == "base" else "base"
        # An intact pipeline in ComfyUI/models/MOSS-Image-Base should not
        # silently inherit an unrelated VAE from the adjacent generic vae/.
        if scope.allowed(preferred) and (preferred / "transformer").is_dir() and not (folder / "transformer").is_dir():
            roots.append(preferred)
        roots.extend((folder, preferred, parent, parent / CATALOG[other]["id"].split("/")[1]))
    if scope.scoped():
        return list(dict.fromkeys(p for p in roots if scope.allowed(p) and p.is_dir()))
    hub = Path(os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
               or _hub_home() / "hub").expanduser().absolute()
    modelscope = Path(os.environ.get("MODELSCOPE_CACHE") or
                      Path.home() / ".cache/modelscope/hub").expanduser().absolute()
    for tag in (variant, "sft" if variant == "base" else "base"):
        repo = CATALOG[tag]
        roots.extend((modelscope / "models" / repo["id"], modelscope / repo["id"]))
        snapshots = hub / ("models--" + repo["id"].replace("/", "--")) / "snapshots"
        roots.append(snapshots / repo["revision"])
        if snapshots.is_dir():
            roots.extend(sorted(p for p in snapshots.iterdir() if p.is_dir()
                                and re.fullmatch("[0-9a-f]{40}", p.name)))
    return list(dict.fromkeys(p for p in roots if p.is_dir()))


def _split_weights(root, part, variant):
    aliases = {"transformer": ("unet",), "text_encoder": ("clip",), "vae": ()}
    for directory in (SPLIT[part], *aliases[part]):
        folder = root / directory
        if scope.scoped() and not scope.allowed(folder):
            continue
        if file := _find_split(folder, part, variant):
            return file
        if not folder.is_dir():
            continue
        # Restrict automatic discovery to one subdirectory level. Do not
        # traverse junctions or select a random model when several match.
        candidates = []
        for sub in sorted(folder.iterdir()):
            if sub.is_symlink() or sub.is_junction() or not sub.is_dir():
                continue
            if file := _find_split(sub, part, variant):
                candidates.append(file)
        if len(candidates) > 1:
            raise UserError(f"找到多个匹配的组件，请显式指定 model.{part}")
        if candidates:
            return candidates[0]
    return None


def _find_split(folder, part, variant):
    if not folder.is_dir():
        return None
    known = {
        "transformer": [f"moss-image-{variant}-dit-int8-convrot.safetensors",
                        f"mossImage_{variant}_qkv_pruned_int8c.safetensors"],
        "text_encoder": ["qwen3.5_9b.safetensors", "qwen3.5_9b_bf16.safetensors",
                         "qwen_3.5_9b.safetensors", "qwen3_5_9b.safetensors",
                         "qwen3.5_9b_w4a8_gptq.safetensors", "qwen3.5_9b_int8_convrot.safetensors"],
        "vae": ["flux2-vae.safetensors", "flux2_vae.safetensors", "flux2-vae_small.safetensors"],
    }
    for name in known[part]:
        if (folder / name).is_file():
            return folder / name
    if part == "transformer":
        candidates = [p for p in folder.glob("*.safetensors")
                      if _variant(p.name) == variant and not any(
                          token in p.name.lower() for token in ("lora", "lokr", "loha", "boft"))]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise UserError(f"匹配到多个 {variant} 底模，请显式指定 model.transformer")
    return None


def index_files(path):
    mapping = read_json(path).get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise UserError(f"无效的 weight_map {path}")
    for name in mapping.values():
        if (not isinstance(name, str) or "/" in name or "\\" in name or ":" in name
                or "\0" in name or not name.endswith(".safetensors")):
            raise UserError(f"无效分片名 {name}")
    return mapping


@dataclass
class Plan:
    repo: dict
    cache: Path
    strict: bool
    max_download_gib: float = 0.
    sources: dict = field(default_factory=dict)
    missing: dict = field(default_factory=dict)
    pinned: dict = field(default_factory=dict)
    explicit: dict = field(default_factory=dict)

    def _origin(self, part, path):
        if path in self.missing.values():
            return "pending"
        if path.parent == Path(__file__).with_name("profiles"):
            return "profile"
        source = self.explicit.get(part)
        if source and (path == source or path.is_relative_to(source)):
            return "explicit"
        if path.is_relative_to(self.cache / "objects"):
            return "cache"
        return "local"

    def summary(self):
        total = sum(self.repo["files"][k]["size"] for k in self.missing)
        resumed = 0
        for name, file in self.missing.items():
            partial = file.with_suffix(file.suffix + ".part")
            if partial.is_file() and not partial.is_symlink():
                size = partial.stat().st_size
                if size <= self.repo["files"][name]["size"]:
                    resumed += size
        return dict(repo=self.repo["id"], revision=self.repo["revision"], offline=self.strict,
                    cache=str(self.cache), download_bytes=total, missing=list(self.missing),
                    remaining_bytes=total - resumed, max_download_gib=self.max_download_gib,
                    origins={k: [self._origin(k, p) for p in v] for k, v in self.sources.items()},
                    files={k: [str(p) for p in v] for k, v in self.sources.items()})

    def ensure(self, allow_download, emit):
        if self.missing and (not allow_download or self.strict):
            reason = "严格离线" if self.strict else "只读检查，运行 fetch 或 run 可自动补齐"
            raise UserError(f"{reason}，缺失 {', '.join(self.missing)}，"
                            f"共 {self.summary()['download_bytes']} 字节")
        if not self.missing:
            return
        info = self.summary()
        if self.max_download_gib and info["download_bytes"] > self.max_download_gib * 2**30:
            raise UserError(f"缺件大小超出 model.max_download_gib={self.max_download_gib}，"
                            "请在本地提供权重或调整上限")
        cache = plain_path(self.cache)
        existing = next((p for p in (cache, *cache.parents) if p.is_dir()), None)
        if existing is None or shutil.disk_usage(existing).free < info["remaining_bytes"]:
            raise UserError(f"下载缓存空间不足，还需 {info['remaining_bytes']} 字节 {self.cache}")
        for name, file in self.missing.items():
            download(self.repo, name, file, emit)

    def resolve_file(self, name, dirs, *, require_pinned=False):
        spec = self.repo["files"].get(name)
        for folder in dirs:
            file = folder / Path(name).name
            if file.is_file():
                if require_pinned and spec:
                    self.pinned[file] = spec
                return file
        if not spec:
            raise UserError(f"自定义模型缺失分片 {name}，请在本地补齐")
        path = self.cache / "objects" / (spec.get("sha256") or spec["git"]) / Path(name).name
        self.pinned[path] = spec
        if not path.is_file():
            self.missing[name] = path
        return path


def _official_shards(plan, name, files):
    """An index or architecture JSON is optional for a complete, pinned shard set."""
    specs = plan.repo["files"]
    expected = {k for k in specs if k.startswith(name + "/") and k.endswith(".safetensors")}
    shards = {f"{name}/{p.name}": p for p in files if p.suffix == ".safetensors"}
    if len(expected) < 2 or shards.keys() != expected:
        return False
    if not all(path.is_file() and path.stat().st_size == specs[k]["size"]
               for k, path in shards.items()):
        return False
    # Size only identifies a candidate. The full check before training also
    # verifies every SHA-256, preventing mixed or renamed Base/SFT shards.
    plan.pinned.update({path: specs[k] for k, path in shards.items()})
    return True


def _weights(plan, name, dirs, source, roots, variant):
    if source and source.is_file():
        if source.suffix.lower() != ".safetensors":
            raise UserError(f"model.{name} 需要 safetensors 权重或本地目录")
        return [source]
    official = [n for n in plan.repo["files"] if n.startswith(name + "/") and
                n.endswith((".safetensors", ".index.json"))]
    fragments = False
    for folder in ([source] if source else dirs):
        indices = list(folder.glob("*.safetensors.index.json"))
        if len(indices) > 1:
            raise UserError(f"分片索引不唯一 {folder}")
        if indices:
            index = indices[0]
            names = sorted(set(index_files(index).values()))
            files = [folder / k for k in names]
            if all(p.is_file() for p in files):
                return [*files, index]
            if {f"{name}/{k}" for k in names} != {k for k in official if k.endswith(".safetensors")}:
                raise UserError(f"自定义索引缺失分片 {index}")
            fragments = True
            continue
        files = list(folder.glob("*.safetensors"))
        if name == "transformer" and files:
            compatible = [p for p in files if _dit_variant(p) in (None, variant)]
            if source == folder and not compatible:
                raise UserError(f"model.transformer 目录中的权重与 variant={variant} 不一致")
            files = compatible
        if not files:
            continue
        if name == "vae" and not (folder / "config.json").exists() and source is None:
            candidate = _split_weights(folder.parent, name, variant)
            if candidate:
                return [candidate]
            if not (folder / "diffusion_pytorch_model.safetensors").is_file():
                continue  # Generic ComfyUI vae/ also contains unrelated autoencoders.
            files = [folder / "diffusion_pytorch_model.safetensors"]
        if len(files) == 1 and "-of-" not in files[0].name:
            return files
        if _official_shards(plan, name, files):
            return sorted(files)
        if not all(f"{name}/{p.name}" in official for p in files):
            raise UserError(f"{folder} 需要唯一的权重文件或分片索引")
        fragments = True
    if source and not fragments:
        raise UserError(f"显式指定的 model.{name} 目录中没有可用权重 {source}")
    if not source:
        for root in roots:
            if weight := _split_weights(root, name, variant):
                return [weight]
    # Only pin local shards when assembling a pipeline across different sources.
    return [plan.resolve_file(k, dirs, require_pinned=fragments) for k in official]


def _tokenizer_files(plan, dirs, roots, source):
    if source:
        if not source.is_dir():
            raise UserError("model.tokenizer 必须为本地目录")
        if files := split_tokenizer(roots, source):
            return files
        if not any((source / name).is_file() for name in ("tokenizer.json", "tokenizer_config.json",
                                                          "chat_template.jinja")):
            raise UserError(f"显式指定的 model.tokenizer 目录缺少分词器文件 {source}")
    else:
        # A coherent local set wins over combining files from partial snapshots.
        for folder in dirs:
            config = folder / "tokenizer_config.json"
            template = folder / "chat_template.jinja"
            if ((folder / "tokenizer.json").is_file() and config.is_file()
                    and (template.is_file() or read_json(config).get("chat_template"))):
                dirs = [folder]
                break
    # Resolve the complete HF layout provisionally. A partial snapshot must
    # not force a download when ComfyUI already has the verified equivalent.
    candidate = Plan(plan.repo, plan.cache, plan.strict)
    files = [candidate.resolve_file("tokenizer/" + k, dirs)
             for k in ("tokenizer.json", "tokenizer_config.json")]
    if not files[1].is_file() or not read_json(files[1]).get("chat_template"):
        files.append(candidate.resolve_file("tokenizer/chat_template.jinja", dirs))
    elif (template := files[1].parent / "chat_template.jinja").is_file():
        files.append(template)
    if candidate.missing and not source:
        if local := split_tokenizer(roots, None):
            return local
    plan.missing.update(candidate.missing)
    plan.pinned.update(candidate.pinned)
    return files


def plan_models(model, variant="base", *, transformer_only=False):
    roots = _roots(model, variant)
    cache = Path(model["cache_dir"]) if model["cache_dir"] else _hub_home() / "lp-trainer"
    plan = Plan(CATALOG[variant], cache, offline(model), model.get("max_download_gib", 0.))
    for name in (("transformer",) if transformer_only else COMPONENTS):
        source = Path(model[name]) if model[name] else None
        dirs = [r / name for r in roots if (r / name).is_dir() and
                (name != "transformer" or _variant(str(r)) in (variant, None))]
        if name == "transformer" and source and _dit_variant(source) not in (variant, None):
            raise UserError(f"model.transformer 路径与 variant={variant} 不一致")
        if source:
            plan.explicit[name] = source
            if not source.exists():
                raise UserError(f"显式指定的 model.{name} 不存在 {source}")
            if source.is_dir():
                dirs = [source, *(p for p in dirs if p != source)]
        if name == "tokenizer":
            files = _tokenizer_files(plan, dirs, roots, source)
        else:
            config_dirs = dirs + [r / name for r in roots if (r / name).is_dir() and r / name not in dirs]
            weights = _weights(plan, name, dirs, source, roots, variant)
            if name == "transformer" and any(_dit_variant(p) not in (None, variant) for p in weights):
                raise UserError(f"model.transformer 权重与 variant={variant} 不一致")
            # A standalone file in a model component directory should use its
            # matching architecture before consulting a generic models root.
            if len({p.parent for p in weights}) == 1 and weights[0].parent.name == name:
                config_dirs = list(dict.fromkeys([weights[0].parent, *config_dirs]))
            config = None
            if not any((p / "config.json").is_file() for p in config_dirs):
                config = profile(name, weights, official_shards=_official_shards(plan, name, weights))
            if config is None:
                config = plan.resolve_file(name + "/config.json", config_dirs)
            else:
                plan.pinned[config] = plan.repo["files"][name + "/config.json"]
            files = [config, *weights]
        plan.sources[name] = files
    scope.verify(plan)
    return plan
