"""Short-lived desktop update actions. No network request on status, ordinary launch or during training."""

import re
import shutil
import tempfile
from pathlib import Path

from lp_trainer.files import UserError, atomic_file, exclusive_lock, plain_path, read_json, sha256, write_json

from . import deploy, github, install, release, switch, update_zip
from .inventory import checked, platform_check


def _ticket(folder, name, token=None):
    record = read_json(checked(folder, name + ".json"))
    info = record["release"]
    release.identity(info)
    if (not re.fullmatch(r"[a-f0-9]{64}", str(info["sha256"])) or token is not None and info["sha256"] != token):
        raise UserError("更新版本已变化，请重新检查")
    return record


def _present(current, info, state):
    return {"state": state, "current": release.identity(current), "release": release.identity(info),
            "bytes": info["bytes"], "token": info["sha256"], **update_zip.notes(info),
            "dependencies": current["lock"] != info["lock"]}


def _check(folder, current, source, asset=None):
    info = update_zip.index(source)
    if asset and (info["sha256"], info["revision"], info["trainer"], info["bytes"]) != (
            asset.digest, asset.revision, asset.version, asset.size):
        raise UserError("发行文件与更新清单不匹配，请重新检查。")
    if not release.compare(current, info):
        return {"state": "current", "current": release.identity(current)}
    write_json(plain_path(folder / "offer.json"), {"release": info, "source": source})
    return _present(current, info, "available")


def _stage(project, folder, current, token, notify):
    offer = _ticket(folder, "offer", token)
    if (folder / "ready.json").is_file():
        try:
            prepared, payload, _ = _prepared(folder, current, token)
        except (OSError, ValueError, KeyError):
            pass
        else:
            # Re-selecting the same file must not build a second multi-GB runtime.
            with tempfile.TemporaryDirectory(dir=folder, prefix="check-") as tmp:
                update_zip.extract(payload, prepared, Path(tmp) / "app")
            return _present(current, prepared, "ready")
    info, source = offer["release"], offer["source"]
    if not release.compare(current, info) or update_zip.index(source) != info:
        raise UserError("版本已变化，请重新检查并确认")
    with tempfile.TemporaryDirectory(dir=folder, prefix="review-") as tmp:
        scratch = plain_path(Path(tmp))
        file = plain_path(source)
        stored = scratch / "verified.zip"
        shutil.copyfile(file, stored)
        app = scratch / "app"
        incoming = update_zip.extract(stored, info, app)
        switch.check_changes(project, current, incoming)
        runtime = None
        if incoming["lock"] != current["lock"]:
            # This is an independent, verified staging area. Never touch the live environment.
            notify("正在准备新版训练依赖")
            install.install(app, "online", notify, engine=incoming["trainer"], cache=project / "local/setup-downloads")
            runtime = Path(tempfile.mkdtemp(dir=folder, prefix="runtime-"))
            (app / "local/runtime").rename(runtime / "ready")
        cached = plain_path(folder / (token + ".zip"))
        if cached.exists():
            if not cached.is_file() or cached.stat().st_size != info["bytes"] or sha256(cached) != token:
                raise UserError("下载目标已有不同内容，未覆盖。")
        else:
            with atomic_file(cached, replace=False) as tmpfile:
                stored.replace(tmpfile)
        write_json(plain_path(folder / "ready.json"), {"release": info, "base": release.identity(current),
                   "runtime": runtime.name if runtime else None})
        try:
            (folder / "offer.json").unlink()
        except OSError:
            pass
    return _present(current, info, "ready")


def _prepared(folder, current, token):
    record = _ticket(folder, "ready", token)
    info = record["release"]
    if release.identity(current) != record.get("base") or not release.compare(current, info):
        raise UserError("上次下载的更新与当前程序不匹配，请重新检查")
    runtime = None
    if current["lock"] != info["lock"]:
        if not re.fullmatch(r"runtime-[a-z0-9_]{8}", str(record.get("runtime"))):
            raise UserError("请重新准备新版依赖")
        runtime = plain_path(folder / record["runtime"] / "ready")
        if not runtime.is_dir():
            raise UserError("找不到已准备的新版依赖，请重新检查")
    payload = checked(folder, info["sha256"] + ".zip")
    return info, payload, runtime


def run(project: Path, action, *, token="", selected=None, notify=lambda _: None):
    platform_check()
    project = deploy.location(project)
    if not (project / release.MANIFEST).is_file():
        if action == "status":
            return {"state": "source"}
        raise UserError("源码工作区不支持覆盖更新，请使用独立安装版")
    current = deploy.inspect(project)
    folder = plain_path(project / "local/updates")
    if action == "status":
        result = {"state": "idle", "current": release.identity(current)}
        if plain_path(folder / "ready.json").is_file():
            try:
                info, _, _ = _prepared(folder, current, None)
                result = _present(current, info, "ready")
            except (OSError, KeyError, ValueError):
                result["message"] = "之前的更新包已失效，请重新选择"
        return result
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(folder / "operation.lock"):
        if action in ("github", "download"):
            if action == "download" and not re.fullmatch("[a-f0-9]{64}", token):
                raise UserError("请重新检查版本")
            asset, message = github.offer(current, token if action == "download" else "")
            if not asset:
                return {"state": "idle", "current": release.identity(current), "message": message}
            if action == "github":
                return {"state": "online", "current": release.identity(current), "revision": asset.revision,
                        "trainer": asset.version, "bytes": asset.size, "token": asset.digest}
            notify("正在从 GitHub 下载并校验更新包…")
            file = github.download(asset, folder, update=True, notify=notify)
            offer = _check(folder, current, str(file), asset)
            # A changed training environment can cost several GB. Keep its
            # separate confirmation even when the application download is automatic.
            if offer["state"] != "available" or offer["dependencies"]:
                return offer
            notify("正在核对本地程序并准备更新…")
            return _stage(project, folder, current, token, notify)
        if action == "local":
            return _check(folder, current, str(selected or ""))
        if not re.fullmatch("[a-f0-9]{64}", token):
            raise UserError("请重新检查版本")
        if action == "stage":
            return _stage(project, folder, current, token, notify)
        if action not in ("verify", "apply"):
            raise UserError("未知更新操作")
        info, payload, runtime = _prepared(folder, current, token)
        with tempfile.TemporaryDirectory(dir=folder, prefix="verify-") as tmp:
            app = plain_path(Path(tmp)) / "app"
            incoming = update_zip.extract(payload, info, app)
            if action == "verify":
                switch.check_changes(project, current, incoming)
                if runtime:
                    install.verify_runtime(runtime, notify)
                return _present(current, info, "verified")
            result = deploy.apply_staged(project, app, incoming, runtime, notify)
        try:
            (folder / "ready.json").unlink()
            if payload.stat().st_size == info["bytes"] and sha256(payload) == token:
                payload.unlink()
            if runtime:
                runtime.parent.rmdir()
        except OSError:
            pass  # Clean up only the just-applied package, never fail a committed update.
        return {"state": "installed", **result}
