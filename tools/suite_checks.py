"""Verify source compatibility and, when requested, an already prepared Git index."""

import ast
import json
import os
import subprocess
import tomllib
from pathlib import Path

from suite_files import ROOT, digest, is_link


def check_manual(files: dict[str, bytes], version: str) -> None:
    """Match the generated handbook to its inputs without starting Node or the engine."""
    source = [version.encode()]
    for name in ("LP-Canvas/src/catalog.json", "LP-Canvas/src/flow/labels.ts"):
        source.append(files[name].replace(b"\r\n", b"\n"))
    document = files.get("LP-Canvas/docs/用户节点手册.md", b"")
    source.append(document.replace(b"\r\n", b"\n"))
    # Older source snapshots predate the English handbook and its dictionaries.
    if "LP-Canvas/src/i18n/english.ts" in files:
        english = files.get("LP-Canvas/docs/Node-Reference.en.md", b"")
        source.append(english.replace(b"\r\n", b"\n"))
        for path in sorted(files):
            if path.startswith("LP-Canvas/src/i18n/en/") and path.endswith(".json"):
                source.append(files[path].replace(b"\r\n", b"\n"))
    stamp = files.get("LP-Canvas/tools/node-manual.sha256.txt", b"").strip()
    if not document or stamp != digest(b"\0".join(source)).encode():
        raise ValueError("用户节点手册缺失或过期，请在 LP-Canvas 运行 npm run docs:nodes 后复查")


def check_license(files: dict[str, bytes], pkg: dict, locked: dict) -> None:
    """Check both distributions, without invalidating pre-MIT source snapshots."""
    bundled = "LP-Trainer/licenses/LP-LatentPilot-MIT.txt"
    if tuple(map(int, pkg["version"].split(".")[:2])) < (0, 4) and "LICENSE" not in files:
        return
    trainer = tomllib.loads(files["LP-Trainer/pyproject.toml"].decode("utf-8-sig"))["project"]
    if not pkg.get("license") == locked.get("license") == trainer.get("license") == "MIT":
        raise ValueError("画布、锁文件和引擎的 MIT 许可声明不一致")
    paths = trainer.get("license-files", [])
    if not all(any(Path(file).match(pattern) for pattern in paths)
               for file in ("licenses/LP-LatentPilot-MIT.txt", "THIRD_PARTY.md")):
        raise ValueError("引擎发行文件缺少 MIT 许可或第三方说明")
    content = files.get("LICENSE", b"").replace(b"\r\n", b"\n")
    if (not content.startswith(b"MIT License\n")
            or b"Permission is hereby granted" not in content
            or b'THE SOFTWARE IS PROVIDED "AS IS"' not in content
            or files.get(bundled, b"").replace(b"\r\n", b"\n") != content):
        raise ValueError("项目 MIT 许可和随附文本缺失、不完整或不一致")


def check(files: dict[str, bytes]) -> dict:
    def read(key):
        return json.loads(files[key])

    pkg = read("LP-Canvas/package.json")
    lock = read("LP-Canvas/package-lock.json")
    if not pkg["version"] == lock["version"] == lock["packages"][""]["version"]:
        raise ValueError("画布 package.json 与 package-lock.json 的版本号不一致")
    check_license(files, pkg, lock["packages"][""])
    api = read("LP-Canvas/src/catalog.json")
    caps = api["capabilities"]
    schema = read("LP-Trainer/schema.json")
    module = ast.parse(files["LP-Trainer/src/lp_trainer/__init__.py"])
    versions = [
        ast.literal_eval(node.value)
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets)
    ]
    if versions != [schema["engine_version"]] or versions != [caps["engine_version"]]:
        raise ValueError("引擎版本与 schema.json 或画布内置目录不一致")
    if caps["components"] != schema["components"]:
        raise ValueError("引擎和画布的组件列表不一致")
    pairs = {f"{c['base_model']}/{c['adapter']}" for c in caps["components"]["compatibility"]}
    if not pairs or pairs != set(api["catalogs"]):
        raise ValueError("画布参数目录未覆盖兼容矩阵")
    for key, item in api["catalogs"].items():
        if (
            item["engine_version"] != versions[0]
            or item["schema_version"] != schema["schema_version"]
            or key != f"{item['base_model']}/{item['adapter']}"
        ):
            raise ValueError(f"参数目录中的版本或组合错误 {key}")
    default = api["catalogs"][f"{schema['base_model']}/{schema['adapter']}"]
    # Canvas adds a node owner to each native field.
    native = {
        k: {a: b for a, b in field.items() if a != "owner"} for k, field in default["fields"].items()
    }
    # The canvas edits a stage row on a separate node. Only data.stages
    # goes into native TOML. Validate this control before comparing flat keys.
    if "data_stages" in caps.get("features", []):
        controls = {"data.end_step": ("training.max_steps", 1000)}
        if "data_stage_epochs" in caps["features"]:
            controls["data.end_epoch"] = ("training.max_epochs", 1)
        if ("data.stages" not in native or
                caps["nodes"].get("data_stage", {}).get("fields") != list(controls)):
            raise ValueError("数据集阶段字段与引擎能力不一致")
        for key, (duration, initial) in controls.items():
            end = native.pop(key, {})
            expected = dict(native[duration], default=initial, minimum=1, detail=end.get("detail"))
            if (end != expected or not end.get("detail")
                    or default["fields"][key].get("owner") != "data_stage"):
                raise ValueError(f"{key} 与引擎训练总量约束不一致")
    if native != schema["fields"]:
        raise ValueError("画布默认组合和引擎原生字段不一致")
    sample = f"tests/contract-v{caps['api']}.json"
    if files[f"LP-Canvas/{sample}"] != files[f"LP-Trainer/{sample}"]:
        raise ValueError("前后端协议样例不一致")
    contract = read(f"LP-Trainer/{sample}")
    if any(contract[key] != caps[key] for key in ("api", "workflow")):
        raise ValueError("协议样例和 API 或工作流版本不一致")
    check_manual(files, pkg["version"])
    return {
        "canvas": pkg["version"],
        "trainer": versions[0],
        "api": caps["api"],
        "workflow": caps["workflow"],
        "schema": schema["schema_version"],
        "pairs": len(pairs),
    }


def compare_engine(files: dict[str, bytes]) -> None:
    """Read the installed engine catalog locally, without importing training libraries here."""
    env = ROOT / "LP-Trainer" / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [
            str(python),
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            "import json;from lp_service.catalog import snapshot;print(json.dumps(snapshot()))",
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        timeout=60,
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    if json.loads(result.stdout) != json.loads(files["LP-Canvas/src/catalog.json"]):
        raise ValueError("已安装引擎实时生成的参数表与前端内置目录不一致，请重新导出后复查")


def check_index_entries(files: dict[str, bytes], entries: bytes) -> None:
    staged = set()
    for row in entries.split(b"\0"):
        if not row:
            continue
        attrs, raw = row.split(b"\t", 1)
        mode, _, stage = attrs.split()
        name = raw.decode("utf8")
        if mode not in (b"100644", b"100755") or stage != b"0" or name in staged:
            raise ValueError(f"暂存区包含嵌套仓库、链接或冲突 {name}")
        staged.add(name)
    if staged != set(files):
        diff = sorted(staged.symmetric_difference(files))
        raise ValueError(f"暂存区与源码清单有 {len(diff)} 处不同，示例 {diff[:6]}")


def check_index(files: dict[str, bytes]) -> None:
    if not (ROOT / ".git").exists() or is_link(ROOT / ".git"):
        raise ValueError("当前总目录还没有 Git 仓库，未执行任何 Git 操作")

    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), *args])

    if Path(os.fsdecode(git("rev-parse", "--show-toplevel")).strip()).resolve() != ROOT:
        raise ValueError("Git 工作区和总目录不一致")
    check_index_entries(files, git("ls-files", "--stage", "-z"))
    if git("diff", "--no-ext-diff", "--no-textconv", "--name-only", "-z"):
        raise ValueError("存在未暂存的源码变更，请重新检查需要提交的内容")
