"""Cross-project QA for two explicitly supplied, trusted checkouts. No ML dependencies."""

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cases(folder, pair):
    component, method = pair
    image_dir = folder / "图片 与 字幕"
    second = folder / "数据 子集"
    model = folder / "模型 目录"
    for path in image_dir, second, model:
        path.mkdir(exist_ok=True)
    yield "defaults", {"components.base_model": component, "components.adapter": method}, image_dir
    yield "custom", {
        "components.base_model": component, "components.adapter": method,
        "model.root": str(model), "model.offline": True, "model.search_dirs": str(model),
        "training.max_epochs": 3, "training.max_steps": 0, "training.schedule": "cosine",
        "training.min_lr_ratio": 0.1, "training.ema_window": 0.75, "training.loss": "huber",
        "training.huber_delta": 0.2, "training.save_every": 0, "training.gradient_accumulation_steps": 2,
        "data.buckets": False, "data.max_tokens": 4097, "data.resolution": 768,
        "data.subsets": json.dumps([{"directory": str(image_dir)}, {"directory": str(second),
                                    "caption_format": "fixed", "fixed_caption": '猫 #, "\n', "weight": 0.7}]),
        f"{method}.blocks": "0, 2, 41", f"{method}.dropout": 0.05,
        "runtime.activation_offload": True, "runtime.cache_dir": str(folder / "编码缓存"),
        "sample_prompts": "测试猫，灰色\nblue eyes #2", "sample.guidance": 1, "sample.use_ema": True,
    }, image_dir


def check(manager):
    sys.path[:0] = [str(ROOT / "src"), str(manager)]
    from lp_trainer import config

    host = importlib.import_module("adapters.lp_trainer.native")
    descriptors = importlib.import_module("adapters.lp_trainer.parameters")
    source = importlib.import_module("adapters.lp_trainer.source")
    if source.issues(ROOT):
        raise ValueError(source.issues(ROOT))
    if len(descriptors.PARAMS) != len(descriptors.FIELDS.keys() - descriptors.MANAGED):
        raise ValueError("Unmapped form fields")
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp).resolve()
        for pair, variant in descriptors.VARIANTS.items():
            schema = config.schema(*pair)
            if list(schema["fields"]) != variant["fields"]:
                raise ValueError(f"Field drift in {pair}")
            for test, overrides, dataset in cases(base, pair):
                draft = {"architecture": schema["fields"]["architecture"]["default"],
                         "name": "测试 猫", "dataset_path": str(dataset), "output_dir": str(base / "output"),
                         "params": {**{p.key: p.default for p in descriptors.PARAMS}, **overrides}}
                queued = base / "config.native.toml"
                queued.write_text(host.render(draft), encoding="utf8")
                parsed = config.load(queued)
                exported, warnings = host.export_parameters(draft)
                if warnings:
                    raise ValueError(warnings)
                native = base / "portable.toml"
                native.write_text(exported, encoding="utf8")
                restored = config.load(native)
                if restored.pop("output") != {"parent": draft["output_dir"], "directory": "", "name": draft["name"]}:
                    raise ValueError("Wrong exported output")
                if parsed.pop("output") != {"directory": draft["output_dir"], "parent": "", "name": draft["name"]}:
                    raise ValueError("Wrong queued output")
                if restored != parsed or host.render(host.import_native(exported), export=True) != exported:
                    raise ValueError(f"Roundtrip drift in {pair} {test}")
                if test == "defaults":
                    for key, field in schema["fields"].items():
                        if key in descriptors.MANAGED or key == "model.root":
                            continue
                        section, name = key.split(".")
                        if parsed[section][name] != field["default"]:
                            raise ValueError(f"Wrong default for {pair} {key}")
                print(*pair, test, len(variant["fields"]), "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manager", type=Path, required=True)
    check(parser.parse_args().manager.resolve(strict=True))
