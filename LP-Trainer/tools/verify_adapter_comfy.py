"""Exercise a trusted local ComfyUI adapter loader on CPU, with shape-only base weights.

No inference pipeline, custom nodes or network access are required. Optional
numerical checks allocate one projection at a time. See also verify_comfy.py
for a full-model MOSS test.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def manifest(file, target, transformer, count):
    from lp_trainer.components.registry import REGISTRY
    from lp_trainer.weight_tools import inspect_adapter
    from lp_trainer.weight_tools.layers import layers

    inspection = inspect_adapter(file, target, transformer=transformer)
    report = inspection.report
    if not report["compatible"]:
        raise ValueError(report["errors"] or report["notes"])
    model = REGISTRY.get(report["model"]["target"])
    cls = {"moss_image": "MOSSImage", "anima": "Anima", "krea2": "Krea2"}[model.architecture]
    entries, _ = layers(file, inspection.info)
    base, records = {}, []
    for layer, row in zip(entries, report["layers"], strict=True):
        path = model.comfy_projection(row["name"])
        cols, rows = layer.shape
        part = None
        if model.architecture == "moss_image" and path.endswith((".proj.q", ".proj.k", ".proj.v")):
            part = "qkv".index(path[-1])
            path = path[:-1] + "qkv"
            rows *= 3
        dest = "diffusion_model." + path + ".weight"
        base[dest] = (rows, cols)
        records.append(dict(prefix=layer.prefix, shape=layer.shape, keys=layer.keys, target=dest, part=part,
                            rank=layer.rank, alpha=layer.alpha, adapter=layer.adapter,
                            dora=inspection.info.metadata.get("lp_dora", "direction")))
    return dict(file=str(file), model=model.id, cls=cls, depth=model.projection_schema()["depth"],
                base=base, layers=records, count=count, adapter=report["adapter"], sha256=report["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-dir", type=Path, required=True)
    parser.add_argument("--comfy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--base-model", default="")
    group.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-first", type=int, default=0, help="额外在 CPU 上核对前 N 个投影的数值")
    args = parser.parse_args()
    target, transformer = args.base_model, None
    if args.run_dir:
        saved = json.loads((args.run_dir / "resolved.json").read_bytes())
        target = saved["base_model"]
        if target.startswith("moss_image_"):
            transformer = saved["components"]["transformer"]["config"]
    if args.check_first < 0:
        parser.error("--check-first 要求非负整数")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    jobs = [manifest(file.resolve(strict=True), target, transformer, args.check_first) for file in args.weights]
    probe = Path(__file__).resolve().with_name("adapter_probe.py")
    subprocess.run([str(args.comfy_python.resolve(strict=True)), "-I", "-B", str(probe),
                    str(args.comfy_dir.resolve(strict=True))], input=json.dumps(jobs).encode(), check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


if __name__ == "__main__":
    main()
