"""Real CPU job in a disposable home on a private Windows desktop, using the production EXE."""

import argparse
import subprocess
import time
from uuid import uuid4

from check import ROOT, endpoint
from check_desktop import Desktop, restore_canvas, send, text, user, wait
from measure import measure

PREPARE = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from tests.fixtures import tiny_pipeline
from lp_service.resources import Roots

home = Path(sys.argv[1])
base = home / 'tiny'
tiny_pipeline(base)
Roots(home, [('imports', base), ('data', base / 'data'), ('models', base / 'model')], picker=False)
"""


def prepare(desk):
    trainer = ROOT / "LP-Trainer"
    desk.env.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="",
    )
    subprocess.run(
        [trainer / ".venv/Scripts/python.exe", "-I", "-B", "-X", "utf8", "-c", PREPARE, desk.home],
        cwd=trainer, check=True, timeout=150, env=desk.env, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    raw = (desk.home / "tiny" / "run.toml").read_text(encoding="utf8")
    assert 'device = "cpu"' in raw and 'parent = "runs"' in raw and "max_steps = 4" in raw
    native = raw.replace("max_steps = 4", "max_steps = 512").replace("save_every = 2", "save_every = 0")
    return native.replace('parent = "runs"', f'parent = "{(desk.home / "output").as_posix()}"')


def submission(api, native):
    base = next(r["ref"] for r in api("resources")["roots"] if r["role"] == "imports")
    flow = api("workflows/import", {"native": native, "base": base})
    check = api("checks", {"flow": flow, "target": flow["target"]})

    def checked():
        result = api("checks/" + check["id"])
        return result["state"] != "checking" and result

    status = wait(checked, 120)
    assert status["state"] == "ready", status.get("error")
    return {"request_id": str(uuid4()), "check_id": check["id"], "flow": flow,
            "target": flow["target"], "allow_download": False}


def submit(api, native):
    return api("runs", submission(api, native))


def finish_jobs(desk):
    try:
        if desk.instance and (desk.home / "canvas-instance.json").exists():
            key = desk.prove()
            state = endpoint(desk.port, "monitor?counts=true", key)
            if state["active"]:
                if state["paused"]:
                    endpoint(desk.port, "queue", key, {"paused": False})
                wait(lambda: not endpoint(desk.port, "monitor?counts=true", key)["active"], 240)
    finally:
        desk.close()


def check(footprint=False):
    desk = Desktop()
    print(desk.home)
    try:
        native = prepare(desk)
        process = desk.launch()
        hwnd = desk.window(process)
        wait(lambda: "LP Canvas" in text(hwnd), 30)
        token = desk.prove()

        def api(path, body=None):
            return endpoint(desk.port, path, token, body)

        api("queue", {"paused": True})
        job = submit(api, native)
        assert job["plan"]["total_steps"] == 512
        if footprint:
            assert measure(process.pid, "before")["webview"] > 0
        send(hwnd, 0x112, 0xF020)
        wait(lambda: user.IsIconic(hwnd))
        time.sleep(1.5)
        assert not user.GetDlgItem(hwnd, 100), "paused queue must retain editor"
        # Start a worker while the WebView is already suspended. Native polling
        # alone must be able to detect it, save the draft and release the view.
        api("queue", {"paused": False})
        wait(lambda: user.GetDlgItem(hwnd, 100), 40)
        assert user.IsIconic(hwnd) and "轻量监视 · LP-LatentPilot" in text(hwnd)
        assert user.IsWindowVisible(hwnd)  # still on the taskbar during training
        if footprint:
            time.sleep(2)
            assert measure(process.pid, "parked")["webview"] == 0
        restore_canvas(hwnd)
        wait(lambda: "LP Canvas" in text(hwnd), 30)
        assert hwnd == desk.window(process)
        assert not user.GetDlgItem(hwnd, 100)
        wait(lambda: not api("monitor?counts=true")["active"], 240)
        result = api("runs/" + job["id"])
        assert result["status"] == "succeeded" and result["result"]["integrity"] == "verified"
        events = api("runs/" + job["id"] + "/events?metrics=true&limit=1000")["events"]
        assert [e["step"] for e in events] == list(range(1, 513))
        assert api("runs")["total"] == 1
        print("PASS paused queue, automatic native monitor, same-window restore, 512 steps, verified output")
    finally:
        finish_jobs(desk)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="Also check WebView2 process counts")
    check(parser.parse_args().measure)
