"""Keep the two importable inputs beside a managed run, independent of the editor."""

import json

from lp_trainer.files import UserError, atomic_file, plain_path

from .errors import require


def _documents(record):
    # Keep the submitted graph compact, within the same 2 MiB file import limit.
    # Native uses output.parent; replay must allocate a fresh run, never reuse this directory.
    flow = json.dumps(record["flow"], ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return {"workflow.lpflow.json": flow.encode("utf8"), "config.toml": record["native"].encode("utf8")}


def publish_documents(run, key, directory, record):
    require(run.run_id == key and run.directory == directory, "工作流与任务输出目录不匹配")
    documents = _documents(record)
    for name in documents:
        if plain_path(directory / name).exists():
            raise UserError(f"任务文件已存在，拒绝覆盖 {name}")
    for name, content in documents.items():
        with atomic_file(directory / name, replace=False) as tmp:
            tmp.write_bytes(content)


def verify_documents(directory, record, report):
    if not record.get("documents"):  # Older jobs predate the two files.
        return
    report["documents"] = []
    for name, expected in _documents(record).items():
        try:
            path = plain_path(directory / name)
            if path.is_file() and path.stat().st_size == len(expected) and path.read_bytes() == expected:
                report["documents"].append(name)
                continue
        except (OSError, UserError):
            pass
        report["integrity"] = "failed"
        report["issues"].append(f"{name} 缺失或与提交快照不一致")
