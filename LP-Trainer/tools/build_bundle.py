"""Bundle LP-Trainer source plus a matching wheel and optional local QA record."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from manager_package import guide_files  # noqa: E402

ROOT_FILES = (
    "README.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "THIRD_PARTY.md",
    "requirements-service-win-cu130.txt",
    "requirements-mcp.txt",
    "requirements-win-cu130.txt",
    "requirements-torch-cu130.txt",
    "lp_engine.py",
    "schema.json",
    ".gitignore",
    ".gitattributes",
)
FOLDERS = {
    "src/lp_trainer": {".py", ".json"},
    "src/lp_service": {".py", ".json"},
    "licenses": {".txt"},
    "tools": {".py"},
    "tests": {".py", ".json"},
    "examples": {".toml", ".txt"},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_files():
    paths = [ROOT / name for name in ROOT_FILES] + guide_files(ROOT)
    for name, endings in FOLDERS.items():
        for path in (ROOT / name).rglob("*"):
            if path.is_file() and path.suffix in endings and ".local." not in path.name:
                paths.append(path)
    if any(path.is_symlink() or not path.resolve().is_relative_to(ROOT) for path in paths):
        raise ValueError("Unexpected external path in release")
    return {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in paths}


def package(wheel: Path, evidence: Path | None, out: Path):
    files = source_files()
    version = json.loads(files["schema.json"])["engine_version"]
    if wheel.name != f"lp_trainer-{version}-py3-none-any.whl":
        raise ValueError("Wheel filename and schema version must agree")
    with ZipFile(wheel) as archive:
        installed = {name: archive.read(name) for name in archive.namelist() if ".dist-info/" not in name}
        source = {name[4:]: data for name, data in files.items() if name.startswith("src/")}
        if archive.testzip() or installed != source:
            raise ValueError("Wheel content differs from the current package sources")
    binary = wheel.read_bytes()
    files["wheels/" + wheel.name] = binary
    meta = dict(engine_version=version, wheel_sha256=digest(binary))
    if evidence:
        record = json.loads(evidence.read_bytes())
        if any(record.get(k) != v for k, v in meta.items()):
            raise ValueError("QA record does not match the wheel")
        meta = record
    else:
        meta["status"] = "not tested"
    files["verification.json"] = (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(
        f"{digest(data)}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"LP-Trainer-{version}.zip"
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo("LP-Trainer/" + name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(target) as verify:
        if verify.testzip():
            raise ValueError("Archive verification failed")
    checksum = digest(target.read_bytes())
    with target.with_suffix(".sha256").open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{checksum}  {target.name}\n")
    print(target.name, len(files), checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "local/releases")
    args = parser.parse_args()
    package(args.wheel, args.verification, args.out)
