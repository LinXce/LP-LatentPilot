"""Generate a static adapter profile or stage an independent, clean engine folder.

Run against trusted LP-Trainer sources during development. The manager never
executes this tool for discovery, schema loading, import or validation.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("pyproject.toml", "lp_engine.py", "schema.json", "requirements-torch-cu130.txt",
            "requirements-win-cu130.txt")


def runtime_files(root):
    items = [root / name for name in REQUIRED]
    code = root / "src/lp_trainer"
    items.extend(p for p in code.rglob("*") if p.suffix in (".json", ".py"))
    return sorted(items, key=lambda item: item.relative_to(root).as_posix())


def signature(root):
    digest = hashlib.sha256()
    for item in runtime_files(root):
        key = item.relative_to(root).as_posix()
        if not item.is_file() or item.resolve() != item:
            raise ValueError(f"Missing or redirected runtime file {key}")
        digest.update(key.encode("utf8") + b"\0")
        digest.update(hashlib.sha256(item.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def pinned_versions(root):
    """Use the same locks during environment verification and installation."""
    versions = {}
    for filename in REQUIRED[-2:]:
        for raw in (root / filename).read_text(encoding="utf8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or line == "-r requirements-torch-cu130.txt":
                continue
            item = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)", line)
            if not item or item[1] in versions:
                raise ValueError(f"Invalid or duplicate release pin {line}")
            versions[item[1]] = item[2]
    return versions


def profile(root):
    from lp_trainer.config import schema

    base = schema()
    if json.loads((root / "schema.json").read_text(encoding="utf8")) != json.loads(json.dumps(base)):
        raise ValueError("Stale schema.json. Regenerate it from the current engine before packaging.")
    fields, variants = {}, []
    for pair in base["components"]["compatibility"]:
        data = schema(pair["base_model"], pair["adapter"])
        defaults, overrides = {}, {}
        for key, spec in data["fields"].items():
            first = fields.setdefault(key, spec)
            if spec != first:
                if {**first, "default": spec["default"]} != spec:
                    overrides[key] = spec
                else:
                    defaults[key] = spec["default"]
        variants.append({"base_model": data["base_model"], "adapter": data["adapter"],
                         "fields": list(data["fields"]), "defaults": defaults, "overrides": overrides})
    return {**{k: base[k] for k in ("engine_id", "engine_version", "schema_version", "components",
                                    "exclusive", "requires", "one_of", "subset_fields", "legacy_selectors")},
            "source_sha256": signature(root), "dependencies": pinned_versions(root),
            "fields": fields, "variants": variants}


def guide_files(root):
    """Public reference pages shared by both standalone engine packagers."""
    local = {"01-项目范围.md", "04-验收方案.md", "13-双项目开发与验收.md", "14-独立安装与验收.md"}
    return [p for p in (root / "docs").glob("*.md") if p.name not in local and ".local." not in p.name]


def stage(root, destination):
    dest = destination.absolute()
    if os.path.lexists(dest) or dest.resolve() != dest or dest.is_relative_to(root / "src"):
        raise ValueError(f"Use a new, independent engine directory: {dest}")
    expected = profile(root)["source_sha256"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".lp-stage-") as work:
        candidate = Path(work) / "engine"
        selected = runtime_files(root) + guide_files(root) + [
            root / "README.md", root / "THIRD_PARTY.md", root / "CHANGELOG.md"]
        for folder, pattern in (("examples", "*.toml"), ("examples", "events.txt"),
                                ("licenses", "*.txt"), ("tools", "*.py")):
            selected.extend((root / folder).glob(pattern))
        for item in selected:
            if item.resolve() != item or not item.is_file():
                raise ValueError(f"Refusing a redirected file: {item}")
            output = candidate / item.relative_to(root)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, output)
        if signature(candidate) != expected:
            raise ValueError("Runtime changed during staging")
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        candidate.rename(dest)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--contract", action="store_true", help="print the static manager profile")
    actions.add_argument("--output", type=Path, help="create a new directory under the manager's engine root")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    if args.contract:
        sys.stdout.reconfigure(encoding="utf8")
        print(json.dumps(profile(ROOT), indent=2, ensure_ascii=False))
    else:
        print(stage(ROOT, args.output))


if __name__ == "__main__":
    main()
