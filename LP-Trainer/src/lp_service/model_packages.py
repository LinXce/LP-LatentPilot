"""Pinned, component-level downloads. A selection describes stored files, not compute dtype."""

from dataclasses import dataclass
from pathlib import Path

from lp_trainer.components.anima.assets import REPO as ANIMA
from lp_trainer.components.krea2.assets import REPO as KREA
from lp_trainer.components.registry import REGISTRY
from lp_trainer.files import fingerprint
from lp_trainer.models.discovery import CATALOG, COMPONENTS

# The same LFS objects were checked against both publishers' repository listings.
_MOSS = "Comfy-Org/MOSS-Image"
_REV = "2929efe3cdd506c0a430bcfca70a9a8d805cc095"
_DIT = {
    "base": "f601c1e1161915fb3fea003da0c1782e374dd960fbb3978bc0e4e3fa1f2d8e6f",
    "sft": "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f",
}
_TEXT = {
    "int8": ("INT8 ConvRot", "int8_convrot", 9748121532,
             "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a"),
    "w4a8": ("W4A8 GPTQ", "w4a8_gptq", 7343591088,
             "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c"),
}


@dataclass(frozen=True)
class File:
    repo: str
    revision: str
    remote: str
    name: str
    spec: dict

    @property
    def size(self):
        return self.spec["size"]


@dataclass(frozen=True)
class Package:
    code: str
    label: str
    files: tuple[File, ...]

    @property
    def size(self):
        return sum(file.size for file in self.files)

    @property
    def key(self):
        # Share the encoder, VAE, and tokenizer across variants with identical contents.
        return fingerprint([(f.name, f.spec.get("sha256") or f.spec["git"]) for f in self.files])[:16]

    def relative(self, base, part):
        family = base if part == "transformer" else "shared"
        return Path(family, self.code + "-" + self.key, part)


def _published(repo, part, label):
    prefix = part + "/"
    files = tuple(File(spec.get("repo_id", repo["id"]), spec.get("revision", repo["revision"]),
                       spec.get("filename", name), name[len(prefix):], spec)
                  for name, spec in repo["files"].items() if name.startswith(prefix))
    return Package("original", label, files)


def _single(code, label, name, size, digest, repo=_MOSS, revision=_REV):
    return Package(code, label, (File(repo, revision, name, Path(name).name, {"size": size, "sha256": digest}),))


def choices(base):
    if base == "krea2":
        # The gated RAW model stays local. No tokens, mirror substitution or unofficial repacks.
        return {
            "transformer": [],
            "text_encoder": [_single("fp8", "FP8 Scaled", "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
                                     5242467968, "54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094",
                                     "Comfy-Org/Qwen3-VL", "6676014092425d9eb192d4f2974b5f04d5d6ca02"),
                             _published(KREA, "text_encoder", "BF16")],
            "vae": [_published(KREA, "vae", "Qwen Image VAE")],
            "tokenizer": [_published(KREA, "tokenizer", "Qwen3-VL")],
        }
    if base == "anima":
        return {k: [_published(ANIMA, k, label)] for k, label in zip(
            COMPONENTS, ("BF16", "BF16", "Qwen Image VAE", "Qwen3 + T5"), strict=True)}
    tag = REGISTRY.models[base].variant
    repo = CATALOG[tag]
    return {
        "transformer": [
            _single("int8", "INT8 ConvRot", f"diffusion_models/moss_image_{tag}_int8_convrot.safetensors",
                    5413698958, _DIT[tag]),
            _published(repo, "transformer", "BF16 分片"),
        ],
        "text_encoder": [
            *(_single(code, label, f"text_encoders/qwen3.5_9b_{suffix}.safetensors", size, digest)
              for code, (label, suffix, size, digest) in _TEXT.items()),
            _published(repo, "text_encoder", "BF16 分片"),
        ],
        "vae": [_published(repo, "vae", "Flux 2 VAE")],
        "tokenizer": [_published(repo, "tokenizer", "Qwen3.5")],
    }


def catalog():
    return [{
        "id": key, "name": model.label,
        "parts": {part: [dict(code=p.code, label=p.label, bytes=p.size,
                              repositories=sorted({f.repo for f in p.files})) for p in variants]
                  for part, variants in choices(key).items()},
    } for key, model in REGISTRY.models.items()]
