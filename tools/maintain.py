"""Manage LP-Training-Suite source snapshots with Python 3.12+ (standard library)."""

import argparse
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

import source_snapshots as snapshots
from suite_checks import check, check_index, compare_engine
from suite_files import ROOT, collect, is_link


def arguments():
    p = argparse.ArgumentParser(description="管理两个子项目的源码快照。不会初始化 Git、提交或联网。")
    p.add_argument("--store", type=Path, default=snapshots.STORE, help="工作区外的版本目录")
    sub = p.add_subparsers(dest="action", required=True)
    checks = sub.add_parser("check", help="检查源码、版本和接口样例")
    checks.add_argument("--live", action="store_true", help="还校验当前后端环境的完整参数目录")
    checks.add_argument("--staged", action="store_true", help="只读核对已有 Git 仓库的暂存区")
    sub.add_parser("files", help="列出将纳入快照的文件")
    sub.add_parser("list", help="查看本地快照")
    add = sub.add_parser("save", help="保存并逐文件校验新版本")
    add.add_argument("note", help="本次改动及测试情况")
    for key, title in (
        ("verify", "校验归档"),
        ("diff", "对比当前源码和快照"),
        ("restore", "恢复到新目录"),
        ("paths", "为与快照一致的源码生成 Git 文件清单"),
    ):
        action = sub.add_parser(key, help=title)
        action.add_argument("id", nargs="?", default="latest", help="快照编号，默认使用最近一份")
        if key == "restore":
            action.add_argument("--to", type=Path, required=True, help="尚不存在的新目录")
    return p.parse_args()


def display(versions):
    if not versions:
        return "工作中，尚未通过静态配套检查"
    return (
        "画布 {canvas}  引擎 {trainer}  API {api}  工作流 {workflow}  配置 {schema}  {pairs} 种组合"
    ).format(**versions)


def main():
    args = arguments()
    store = snapshots.outside_tree(args.store)
    if args.action == "list":
        print(store)
        for key in reversed(snapshots.snapshots(store)):
            try:
                info = snapshots.metadata(snapshots.locate(store, key))
                print(key, display(info["versions"]), info["note"])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                print(key, "清单异常", exc, file=sys.stderr)
        return
    if args.action == "restore":
        folder = snapshots.restore(store, args.id, args.to)
        print(f"恢复并核对完成  {folder}")
        return
    if args.action == "verify":
        info, files = snapshots.load(store, args.id)
        print(info["id"], len(files), "个文件核对通过", info["sha256"])
        return

    files = collect()
    if args.action == "files":
        print("\n".join(sorted(files)))
        return
    if args.action == "save":
        try:
            versions = check(files)
        except (ValueError, KeyError, TypeError, SyntaxError, AttributeError) as e:
            versions = None
            print(f"配套检查未通过，保存为工作中版本  {e}", file=sys.stderr)
        path = snapshots.save(store, files, args.note, versions)
        print(display(versions))
        print(f"已保存并核对 {len(files)} 个文件  {path}")
        return
    if args.action == "check":
        versions = check(files)
        if args.live:
            compare_engine(files)
            print("实时引擎目录与前端一致")
        if args.staged:
            check_index(files)
            print("暂存区与源码清单一致")
        print(f"{len(files)} 个文件  {display(versions)}")
        return

    info, old = snapshots.load(store, args.id)
    changes = list(snapshots.changes(files, old))
    print(f"对照 {info['id']}  共 {len(changes)} 项改动")
    if args.action == "diff":
        for kind, key in changes:
            print(kind, key)
        return
    if changes:
        raise ValueError("源码已变化，请复核并另存新快照，再生成清单")
    check(files)
    local = ROOT / "local"
    if is_link(local):
        raise ValueError("local 不能是目录链接")
    local.mkdir(exist_ok=True)
    path = local / (info["id"] + ".paths")
    data = b"".join(name.encode("utf8") + b"\0" for name in sorted(files))
    if not path.exists():
        with path.open("xb") as target:
            target.write(data)
    if is_link(path) or path.read_bytes() != data:
        raise ValueError("已有同名清单内容不符，已保留原件")
    print(f"仅生成清单，共 {len(files)} 个文件  {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        SyntaxError,
        OSError,
        BadZipFile,
        subprocess.SubprocessError,
        RuntimeError,
    ) as exc:
        print(f"检查未通过  {exc}", file=sys.stderr)
        sys.exit(1)
