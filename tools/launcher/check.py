"""Exercise the built Windows app only with isolated homes, ephemeral ports and no visible UI."""

import json
import shutil
import socket
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "LP-LatentPilot.exe"


def invoke(home, port, *options):
    result = subprocess.run(
        [EXE, "--home", home, "--port", str(port), "--no-open", "--no-picker", *options],
        creationflags=subprocess.CREATE_NO_WINDOW,
        capture_output=True,
        timeout=45,
        cwd=home.parent,
        encoding="utf-8",
        errors="replace",
    )
    return result.returncode, (result.stdout + result.stderr).strip()


def endpoint(port, path, token=None, body=None):
    c = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        headers = (
            {"X-LP-Session": token, "Content-Type": "application/json"} if token else {"X-LP-Canvas": "1"}
        )
        data = json.dumps(body) if body else None
        c.request("POST" if data else "GET", "/api/v1/" + path, data, headers)
        r = c.getresponse()
        assert r.status in (200, 202), (path, r.status)
        return json.loads(r.read())
    finally:
        c.close()


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def verify(home, port, *, concurrent, from_script=False):
    start = time.perf_counter()
    if concurrent:
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda _: invoke(home, port), range(3)))
    else:
        results = [invoke(home, port)]
    duration = time.perf_counter() - start
    assert any(ok == 0 for ok, _ in results), results
    session = endpoint(port, "session")
    token = session["token"]
    roots = endpoint(port, "resources", token)
    # Never send a control to a service unless it proves ownership of this unique test home.
    assert any(r["path"] == str(home / "output") and r["role"] == "output" for r in roots["roots"])
    text = (home / "canvas-instance.json").read_text(encoding="utf8")
    current = json.loads(text)
    assert session["instance"] == current["instance"]
    try:
        assert all(ok == 0 and f"127.0.0.1:{port}/" in msg for ok, msg in results), results
        assert sum("已启动" in msg for _, msg in results) == (0 if from_script else 1), results
        assert token not in text and not current["picker"]
        assert current["canvas"] == str(ROOT / "LP-Canvas/dist")
        then = time.perf_counter()
        code, message = invoke(home, port)
        warm = time.perf_counter() - then
        assert code == 0 and "已连接" in message, message
        assert endpoint(port, "session")["instance"] == current["instance"]
        code, message = invoke(home, port, "--monitor")
        assert code == 0 and message.endswith("/monitor.html"), message
        assert endpoint(port, "monitor", token)["run"] is None
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/monitor.html")
            reply = conn.getresponse()
            assert reply.status == 200 and reply.headers["cache-control"] == "no-store"
            assert "轻量监视 · LP-LatentPilot" in reply.read().decode("utf-8")
        finally:
            conn.close()
        assert invoke(home.parent / "另一目录", port)[0] != 0
        assert invoke(home, free_port())[0] != 0
        assert endpoint(port, "runs", token)["total"] == 0
        print(f"PASS ready {duration:.3f}s, reopen {warm:.3f}s, concurrent={concurrent}, conflicts refused")
    finally:
        assert endpoint(port, "session")["instance"] == current["instance"]
        endpoint(port, "service/shutdown", token, {"confirm": True, "ids": []})
        until = time.monotonic() + 15
        while (home / "canvas-instance.json").exists() and time.monotonic() < until:
            time.sleep(0.08)
        assert not (home / "canvas-instance.json").exists()
    return session["instance"]


def main():
    data = EXE.read_bytes()
    offset = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[offset : offset + 4] == b"PE\0\0"
    assert struct.unpack_from("<H", data, offset + 4)[0] == 0x8664
    assert struct.unpack_from("<H", data, offset + 24 + 68)[0] == 2  # GUI
    (ROOT / "local").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="EXE 启动 & 测试 ", dir=ROOT / "local"))
    home = root / "本机 服务"
    print(root)
    # A detached copy must fail locally, never fall back to PATH or the caller's cwd.
    with tempfile.TemporaryDirectory(dir=root) as standalone:
        detached = Path(standalone) / EXE.name
        detached.write_bytes(data)
        missing = subprocess.run(
            [detached, "--no-open"],
            capture_output=True,
            cwd=ROOT,
            timeout=8,
            creationflags=subprocess.CREATE_NO_WINDOW,
            encoding="utf-8",
        )
        assert missing.returncode != 0 and "LP-Trainer" in missing.stderr and "python.exe" in missing.stderr
    assert invoke(home, 0)[0] != 0
    assert not home.exists()
    private = root / "已有同名文件"
    private.mkdir()
    marker = private / "canvas-instance.json"
    marker.write_bytes(b"keep this file")
    assert invoke(private, free_port())[0] != 0
    assert marker.read_bytes() == b"keep this file"
    assert not (private / "runs.sqlite3").exists()
    with socket.socket() as conflict:
        conflict.bind(("127.0.0.1", 0))
        conflict.listen()
        other = root / "占用"
        assert invoke(other, conflict.getsockname()[1])[0] != 0
        assert not (other / "runs.sqlite3").exists()
    port = free_port()
    first = verify(home, port, concurrent=True)
    # A previous crash may leave a descriptor but not the OS lock.
    (home / "canvas-instance.json").write_text(
        json.dumps({"kind": "lp-canvas-v1", "instance": first, "port": port}), encoding="utf8"
    )
    assert verify(home, port, concurrent=False) != first
    print("PASS native x64 GUI, non-project cwd, Unicode, service reuse and stale descriptor")
    # Users can reopen a service started with this version of the older entry point.
    if pwsh := shutil.which("pwsh.exe"):
        port = free_port()
        subprocess.run(
            [
                pwsh,
                "-NoLogo",
                "-NonInteractive",
                "-File",
                ROOT / "LP-Canvas/Start-Canvas.ps1",
                "-NoOpen",
                "-NoPicker",
                "-ServiceHome",
                home,
                "-Port",
                str(port),
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
            cwd=root,
            check=True,
            timeout=45,
        )
        verify(home, port, concurrent=False, from_script=True)
        print("PASS reattach to service created by Start-Canvas.ps1")


if __name__ == "__main__":
    main()
