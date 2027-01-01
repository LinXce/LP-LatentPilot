"""Check a locally built offline ZIP on a private desktop in a fresh directory."""

import argparse
import ctypes as c
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check import ROOT, endpoint, free_port  # noqa: E402
from check_desktop import Desktop, Process, enumerate_window, kernel, send, text, user, wait  # noqa: E402

user.IsWindowVisible.argtypes = [c.c_void_p]

def extract(archive, target):
    raw = archive.with_suffix(".zip.sha256").read_text("utf8")
    with archive.open("rb") as src:
        assert hashlib.file_digest(src, "sha256").hexdigest() == raw.split()[0]
    root = "LP-LatentPilot/"
    target.mkdir()
    with zipfile.ZipFile(archive) as suite:
        meta = suite.read(root + "suite.json")
        manifest = json.loads(meta)
        files = manifest["sha256"]
        assert manifest["offline"] and manifest["product"] == root[:-1]
        assert len(suite.infolist()) == len(files) + 1
        assert set(suite.namelist()) == {root + k for k in files} | {root + "suite.json"}
        assert not any(k.split("/")[0] in {"user", "output", "cache", "workflows"}
                       or k.startswith("local/") and not k.startswith("local/installer/") for k in files)
        for name, expected in files.items():
            assert "\\" not in name and all(part not in ("", ".", "..") and ":" not in part
                and not part.endswith((".", " ")) and not Path(part).is_reserved() for part in name.split("/"))
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            sha = hashlib.sha256()
            with suite.open(root + name) as src, dest.open("xb") as out:
                while part := src.read(2**20):
                    out.write(part)
                    sha.update(part)
            assert sha.hexdigest() == expected, name
        (target / "suite.json").write_bytes(meta)
    print("PASS ZIP contents, hashes, no workspace", len(files), manifest["trainer"], manifest["canvas"])
    return manifest


def native_wizard(app, *flags):
    desk = Desktop()
    process = None
    try:
        process = Process(desk.name, list(flags), app.parent, desk.env, executable=app / "LP-LatentPilot.exe")

        def visible():
            found = []

            @enumerate_window
            def collect(hwnd, _):
                if user.IsWindowVisible(hwnd) and text(hwnd) == "LP-LatentPilot · 安装与修复":
                    found.append(hwnd)
                return True

            user.EnumDesktopWindows(desk.handle, collect, 0)
            assert process.poll() is None, process.poll()
            return next(iter(found), None)

        main = wait(visible, 20)
        time.sleep(1.8)
        assert user.IsWindowEnabled(main)
        send(main, 0x10)
        assert process.wait(15) == 0
        print("PASS EXE installation UI", flags or "first launch")
    finally:
        if process:
            if process.poll() is None:
                process.terminate()
                process.wait(5)
            kernel.CloseHandle(process.handle)
        desk.close()


def cli(app, *args, expected=0, cwd=None):
    proc = subprocess.run(
        args, cwd=cwd or app.parent, creationflags=subprocess.CREATE_NO_WINDOW,
        stdin=subprocess.DEVNULL, capture_output=True, timeout=440, encoding="utf8", errors="replace",
        env={**os.environ, "PYTHONPATH": "Z:/missing", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )
    assert proc.returncode == expected, (proc.returncode, proc.stdout[-800:], proc.stderr[-1000:])
    return proc.stdout or proc.stderr


def service(app, home):
    runner = app / "LP-LatentPilot.exe"
    boot = app / "local/installer/python/python.exe"
    script = app / "tools/setup.py"
    py = app / "local/runtime/python.exe"
    flags = ["-I", "-B", "-X", "utf8"]
    setup = [boot, *flags, script]
    check = json.loads(cli(app, runner, "--diagnose"))
    assert check["state"] == "ready" and check["storage"] == "custom"
    env = check["environment"]
    assert env["lock"]["managed"] and not env["lock"]["differences"] and not env["lock"]["lock_changed"]
    assert env["installed_version"] == env["engine_version"]
    checked = json.loads(cli(app, *setup, "--check", "--files"))
    assert checked["files"]["checked"] > 10000
    assert str(home) not in json.dumps(checked, ensure_ascii=False)
    print("PASS diagnosis, independent runtime and integrity", checked["files"])
    manifest = json.loads((app / "suite.json").read_text("utf8"))
    assert manifest["trainer"] == env["engine_version"]
    probe = cli(app, py, *flags, "-c",
                "import sys,lp_service.paths as p; print(p.default_home());print(sys.path)")
    assert str(home) in probe and "Z:" not in probe
    native_wizard(app, "--setup")
    desk = Desktop()
    desk.home = home
    try:
        port = desk.port
        proc = Process(desk.name, ["--port", str(port), "--no-picker"], app.parent, desk.env, executable=runner)
        desk.clients.append(proc)
        hwnd = desk.window(proc)
        wait(lambda: text(hwnd) == "LP-LatentPilot · LP Canvas", 30)
        token = desk.prove()
        assert endpoint(port, "diagnostics", token)["lock"] == env["lock"]
        assert endpoint(port, "runs", token)["total"] == 0
        assert json.loads(cli(app, runner, "--diagnose"))["busy"]
        assert "已连接" in cli(app, runner, "--port", str(port), "--no-open")
        assert not (app / "user").exists()
        print("PASS full desktop on relocated runtime and custom workspace")
        send(hwnd, 0x10)
        desk.exited(proc, 35)
    finally:
        desk.close()
    active = app.parent / "独立服务目录"
    port = free_port()
    cli(app, runner, "--no-open", "--home", active, "--no-picker", "--port", str(port))
    try:
        assert json.loads(cli(app, runner, "--diagnose"))["busy"]
        denied = cli(app, *setup, "--repair", expected=1)
        assert "仍在使用" in denied, denied
        assert not any((app / "local").glob("runtime-backup-*"))
        print("PASS repair blocked while serving another --home")
    finally:
        shutdown(active, port)
    port = free_port()
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         app / "LP-Canvas/Start-Canvas.ps1", "-NoPicker", "-NoOpen", "-Port", str(port)],
        cwd=app.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=40, check=True,
    )
    try:
        agent = json.loads(cli(app, "cmd.exe", "/d", "/c", "lp-agent.cmd", "roots", cwd=app))
        token = endpoint(port, "session")["token"]
        roots = endpoint(port, "resources", token)["roots"]
        ref = next(r["ref"] for r in roots if r["role"] == "output" and r["path"] == str(home / "output"))
        assert any(r["ref"] == ref and r["available"] and "path" not in r for r in agent["roots"])
        print("PASS Windows PowerShell and Agent use the same Unicode storage")
    finally:
        shutdown(home, port)


def shutdown(home, port):
    instance = json.loads((home / "canvas-instance.json").read_bytes())
    session = endpoint(port, "session")
    assert session["instance"] == instance["instance"] and instance["port"] == port
    token = session["token"]
    assert endpoint(port, "runs", token)["total"] == 0
    endpoint(port, "service/shutdown", token, {"confirm": True, "ids": []})
    wait(lambda: not (home / "canvas-instance.json").exists(), 18)
    # The service removes the descriptor before Python finishes closing its
    # stdout/stderr handles. Rely on file sharing, not a fixed grace period.
    wait(lambda: all(released(path) for path in home.glob("startup-*.log*")), 30)


def released(path):
    kernel.CreateFileW.restype = c.c_void_p
    kernel.CreateFileW.argtypes = [c.c_wchar_p, c.c_ulong, c.c_ulong, c.c_void_p,
                                   c.c_ulong, c.c_ulong, c.c_void_p]
    handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0, None)
    if handle == c.c_void_p(-1).value:
        return False
    kernel.CloseHandle(handle)
    return True


def relocate(project, storage):
    parent = project.parent.resolve(strict=True)
    moved = parent / "搬迁后 & 新路径"
    target = parent / "外置存储 新盘符"
    if (project.resolve(strict=True).parent != parent or storage.resolve(strict=True).parent != parent
            or moved.resolve().parent != parent or target.resolve().parent != parent
            or moved.exists() or target.exists()):
        raise ValueError("unexpected destination")
    project.rename(moved)
    storage.rename(target)
    boot = moved / "local/installer/python/python.exe"
    args = [boot, "-I", "-B", "-X", "utf8", moved / "tools/setup.py"]
    assert json.loads(cli(moved, *args, "--check", expected=1))["storage"] == "missing"
    storage.mkdir()
    cli(moved, *args, "--storage", storage, expected=1)
    assert not any(storage.iterdir())
    cli(moved, *args, "--storage", target)
    print("PASS missing volume refused, original storage recovered")
    return moved, target


def run_wizard(project, storage):
    # This process is launched by the kit interpreter, before a runtime exists.
    import traceback
    import uuid
    from ctypes import wintypes as w

    user.SetThreadDesktop.argtypes = [w.HANDLE]
    desk = user.CreateDesktopW("LPSetup" + uuid.uuid4().hex, None, None, 0, 0x1ff, None)
    if not desk or not user.SetThreadDesktop(desk):
        raise c.WinError(c.get_last_error())
    import tkinter as tk

    sys.path[:0] = [str(project / "tools"), str(project / "LP-Trainer/src")]
    from provision.wizard import Wizard

    errors = []
    window = tk.Tk()
    window.report_callback_exception = lambda *e: errors.append("".join(traceback.format_exception(*e)))
    wizard = Wizard(window, project)

    def pump():
        deadline = time.monotonic() + 350
        while time.monotonic() < deadline:
            window.update()
            if errors:
                raise RuntimeError(errors)
            if not wizard.busy and wizard.env:
                window.update()
                print(wizard.step, wizard.env["state"], [x["text"] for x in wizard.bar.winfo_children()], flush=True)
                return
            time.sleep(0.035)
        raise TimeoutError("setup worker")

    def click(name):
        for item in wizard.bar.winfo_children():
            if item["text"] == name:
                item.invoke()
                pump()
                return
        raise ValueError(name)

    try:
        pump()
        assert wizard.env["state"] == "missing" and wizard.source.get() == "offline"
        assert not (project / "user").exists()
        click("安装并继续")
        if wizard.step != 1:
            for widget in wizard.body.winfo_children():
                for child in widget.winfo_children():
                    if isinstance(child, tk.Label):
                        print(child["text"])
            raise AssertionError("installation was not completed")
        assert wizard.pending.exists()
        wizard.location.set(str(storage))
        click("继续")
        assert wizard.step == 2 and wizard.env["storage"] == "custom"
        click("扫描本地文件")
        assert wizard.step == 2 and "模型目录" in wizard.status["text"]
        click("跳过")
        assert wizard.step == 3 and not wizard.pending.exists() and not wizard.imported
        assert not (project / "user").exists() and (storage / ".latentpilot-home.json").is_file()
        assert any(x["text"] == "打开训练画布" for x in wizard.bar.winfo_children())
        print("PASS wizard offline install, custom storage, optional model scan and completion")
    finally:
        window.destroy()


def check(archive, *, keep=False):
    local = (ROOT / "local").resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=local, prefix="离线 & 安装 ", delete=not keep) as folder:
        tmp = Path(folder)
        assert tmp.resolve(strict=True).parent == local
        app, storage = tmp / "首次解压", tmp / "本机存储"
        print(tmp)
        storage.mkdir()
        extract(archive, app)
        native_wizard(app)
        assert not (app / "user").exists()
        boot = app / "local/installer/python/python.exe"
        print(cli(app, boot, "-I", "-B", "-u", "-X", "utf8", Path(__file__).resolve(),
                  "--exercise-wizard", app, storage).strip())
        moved, home = relocate(app, storage)
        service(moved, home)
        if not keep:
            wait(lambda: not list((moved / "local/runtime-users").glob("*.lock")), 20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="验收当前工作区构建并信任的离线套件")
    parser.add_argument("file", type=Path, nargs="?")
    parser.add_argument("--keep", action="store_true", help="保留测试工作区和运行环境")
    parser.add_argument("--exercise-wizard", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("请不要禁用断言")
    if args.exercise_wizard:
        run_wizard(*args.exercise_wizard)
    elif args.file:
        check(args.file.resolve(strict=True), keep=args.keep)
    else:
        parser.error("请指定本机构建的离线整合包")
